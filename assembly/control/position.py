"""用 Zu7 的 J6 法兰位姿完成科技核心销的预接近。"""

import mujoco
import numpy as np


# 仿真位置环参数，依次对应 J1～J6。力矩电机的 gear=1，ctrl 单位为 N·m。
_KP = np.array([160.0, 220.0, 140.0, 65.0, 35.0, 12.0])  # N·m/rad
_KD = np.array([22.0, 40.0, 20.0, 6.0, 3.0, 0.8])  # N·m·s/rad
_TORQUE_LIMIT = np.array([100.0, 100.0, 65.0, 35.0, 20.0, 10.0])  # N·m


def _pose_error(site, target_pos: np.ndarray, target_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回世界系下的位置误差（m）和最短旋转向量（rad）。"""
    current_rot = site.xmat.reshape(3, 3)
    # 误差旋转取 R_des @ R_now.T，和 mj_jacSite 的世界系角速度使用同一坐标系。
    delta_quat = np.empty(4)
    mujoco.mju_mat2Quat(delta_quat, (target_rot @ current_rot.T).ravel())
    rotation_error = np.empty(3)
    mujoco.mju_quat2Vel(rotation_error, delta_quat, 1.0)
    return target_pos - site.xpos, rotation_error


class PinPreApproach:
    """规划关节目标、执行一次位置控制预接近，并持续保持到达的位姿。"""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, standoff_m: float, duration_s: float):
        if not np.isfinite(standoff_m) or standoff_m <= 0:
            raise ValueError("Standoff distance must be finite and positive.")
        if not np.isfinite(duration_s) or duration_s < model.opt.timestep:
            raise ValueError("Motion duration must be finite and at least one physics step.")

        self.model = model
        self.data = data
        self.duration_s = duration_s
        self.start_time = data.time
        self.reached = False

        # 核心关节与机械臂关节共用 qpos/qvel。由名字查各自的索引，避免把控制作用到核心上。
        joint_ids = np.array([model.joint(f"zu7_joint_{i}").id for i in range(1, 7)])
        self.qpos_ids = model.jnt_qposadr[joint_ids]
        self.dof_ids = model.jnt_dofadr[joint_ids]
        self.actuator_ids = np.array([model.actuator(f"zu7_joint_{i}_torque").id for i in range(1, 7)])
        self.lower, self.upper = model.jnt_range[joint_ids].T
        self.flange_id = model.site("zu7_flange").id  # 站点与 link_6 坐标系重合
        self.arm_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("zu7_")}

        mujoco.mj_forward(model, data)
        self._check_arm_contacts(data, "Start pose")
        self.q_start = data.qpos[self.qpos_ids].copy()

        # 世界系与 Zu7 基座系重合。pin_tip 的局部 +X 沿装配柱向外，沿该方向留出距离。
        pin = data.site("core_pin_tip")
        pin_x, pin_y, pin_z = pin.xmat.reshape(3, 3).T
        self.pin_tip_pos = pin.xpos.copy()
        self.target_pos = self.pin_tip_pos + standoff_m * pin_x
        # 令 J6 +Z 指向销内侧（-pin_x），用 J6 +Y 对齐 pin_z 确定绕轴滚转角。
        # 这里直接控制 J6 法兰系。标定工具后，可由期望 TCP 位姿和安装变换反算 J6 目标。
        self.target_rot = np.column_stack((-pin_y, pin_z, -pin_x))

        # IK 和碰撞预检都使用独立 MjData，以保持 Viewer 和动力学从真实起点开始。
        probe = mujoco.MjData(model)
        probe.qpos[:] = data.qpos
        probe.eq_active[:] = data.eq_active
        self.q_target = self._solve_ik(probe)
        self._travel = self.q_target - self.q_start

        # 五次曲线只改变沿关节路径的速度。按最多 0.01 rad 的间隔采样检查这条路径。
        samples = max(1, int(np.ceil(np.max(np.abs(self._travel)) / 0.01)))
        for fraction in np.linspace(0.0, 1.0, samples + 1):
            probe.qpos[self.qpos_ids] = self.q_start + fraction * self._travel
            mujoco.mj_fwdPosition(model, probe)
            self._check_arm_contacts(probe, f"Planned path at {fraction:.0%}")

    def _solve_ik(self, probe: mujoco.MjData) -> np.ndarray:
        """以起始构型为种子，迭代求解同时匹配位置和姿态的六轴关节角。"""
        flange = probe.site(self.flange_id)
        q = self.q_start.copy()
        jac = np.zeros((6, self.model.nv))
        # 给姿态误差乘一个等效长度，使平移与转动在同一个最小二乘问题中量级相近。
        weights = np.array([1.0, 1.0, 1.0, 0.2, 0.2, 0.2])
        damping = 1e-5 * np.eye(6)
        for _ in range(300):
            probe.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(self.model, probe)
            mujoco.mj_comPos(self.model, probe)
            dp, dr = _pose_error(flange, self.target_pos, self.target_rot)
            if np.linalg.norm(dp) < 1e-5 and np.linalg.norm(dr) < 1e-4:
                return q

            mujoco.mj_jacSite(self.model, probe, jac[:3], jac[3:], self.flange_id)
            arm_jac = weights[:, None] * jac[:, self.dof_ids]
            error = weights * np.concatenate((dp, dr))
            # 阻尼最小二乘抑制奇异构型附近的大步长，再按比例限步并施加关节限位。
            dq = arm_jac.T @ np.linalg.solve(arm_jac @ arm_jac.T + damping, error)
            dq /= max(1.0, np.max(np.abs(dq)) / 0.15)
            q = np.clip(q + dq, self.lower, self.upper)

        raise RuntimeError(
            f"J6 inverse kinematics did not converge "
            f"(position error {np.linalg.norm(dp) * 1e3:.1f} mm, "
            f"rotation error {np.rad2deg(np.linalg.norm(dr)):.1f} deg)."
        )

    def _check_arm_contacts(self, data: mujoco.MjData, stage: str) -> None:
        # 科技核心内部可能有接触，预接近只检测涉及 Zu7 的接触（含自碰撞和地面）。
        for contact in data.contact:
            first, second = contact.geom
            if first in self.arm_geoms or second in self.arm_geoms:
                raise RuntimeError(f"{stage}: contact between {self.model.geom(first).name} "
                                   f"and {self.model.geom(second).name}.")

    def pose_errors(self) -> tuple[float, float]:
        """从当前仿真状态计算法兰误差，返回米与弧度。"""
        dp, dr = _pose_error(self.data.site(self.flange_id), self.target_pos, self.target_rot)
        return float(np.linalg.norm(dp)), float(np.linalg.norm(dr))

    def step(self) -> None:
        """通过力矩电机执行一步位置伺服，稳定到达后置 reached 供上层切换阶段。"""
        elapsed = self.data.time - self.start_time
        u = min((elapsed + self.model.opt.timestep) / self.duration_s, 1.0)
        # 五次时间缩放在起点和终点的速度、加速度均为零，运动结束后持续发送最终关节目标。
        fraction = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
        fraction_rate = 30.0 * u**2 * (1.0 - u)**2 / self.duration_s
        q_ref = self.q_start + fraction * self._travel
        qd_ref = fraction_rate * self._travel

        # 位置环输出力矩。qfrc_bias 补偿重力及速度偏置，关节角由 MuJoCo 物理积分更新。
        q_error = q_ref - self.data.qpos[self.qpos_ids]
        qd_error = qd_ref - self.data.qvel[self.dof_ids]
        torque = self.data.qfrc_bias[self.dof_ids] + _KP * q_error + _KD * qd_error
        self.data.ctrl[self.actuator_ids] = np.clip(torque, -_TORQUE_LIMIT, _TORQUE_LIMIT)
        mujoco.mj_step(self.model, self.data)
        # 同步积分后的站点、接触和动力学偏置，供到位判断和下一步位置环使用。
        mujoco.mj_forward(self.model, self.data)
        self._check_arm_contacts(self.data, "Position control")
        if any(warning.number for warning in self.data.warning):
            raise RuntimeError("MuJoCo raised a simulation warning during position control.")

        if not self.reached and self.data.time - self.start_time >= self.duration_s + 1.0:
            # 给终点留 1 s 稳定时间，并同时检查法兰位姿与关节速度，避免在尚未停稳时交接。
            pos_error, rot_error = self.pose_errors()
            speed = np.max(np.abs(self.data.qvel[self.dof_ids]))
            if not (pos_error <= 0.001 and rot_error <= np.deg2rad(0.5) and speed <= 0.01):
                raise RuntimeError(f"J6 did not settle at the target "
                                   f"({pos_error * 1e3:.2f} mm, {np.rad2deg(rot_error):.2f} deg, "
                                   f"max joint speed {speed:.3f} rad/s).")
            self.reached = True
