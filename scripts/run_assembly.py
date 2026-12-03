"""在 MuJoCo Viewer 中演示第 1 步：Zu7 的 J6 预接近科技核心销。"""

import argparse
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

# 允许直接执行 scripts/run_assembly.py，无需先安装项目或手动设置 PYTHONPATH。
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from assembly.control.position import PinPreApproach
from assembly.sim.technology_core import MujocoCoreLocks
from assembly.task.state_machine import AssemblyPhase


def report_arrival(approach: PinPreApproach) -> None:
    pos_error, rot_error = approach.pose_errors()
    print(f"J6 已到位并保持，位置误差 {pos_error * 1e3:.3f} mm，"
          f"姿态误差 {np.rad2deg(rot_error):.3f}°。", flush=True)


def draw_target(viewer: mujoco.viewer.Handle, approach: PinPreApproach) -> None:
    """在 Viewer 中画出目标站点和预留距离，标记不参与物理碰撞。"""
    scene = viewer.user_scn
    mujoco.mjv_initGeom(scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, 0.009), approach.target_pos, np.eye(3).ravel(),
                        np.array([0.20, 0.95, 0.35, 0.75], dtype=np.float32))
    mujoco.mjv_initGeom(scene.geoms[1], mujoco.mjtGeom.mjGEOM_LINE,
                        np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array([1.0, 0.72, 0.15, 1.0], dtype=np.float32))
    # 黄线从 J6 目标指向销端。线的长度与停靠距离一致。
    mujoco.mjv_connector(scene.geoms[1], mujoco.mjtGeom.mjGEOM_LINE, 3.0,
                         approach.target_pos, approach.pin_tip_pos)
    scene.ngeom = 2


def run_viewer(approach: PinPreApproach) -> None:
    model, data = approach.model, approach.data
    dt = model.opt.timestep
    # 物理按 XML 的时间步运行，显示接近 60 Hz。每帧推进多个物理步，避免渲染拖慢运动。
    steps_per_frame = max(1, round(1 / (60 * dt)))
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            # 从侧前方看销轴，便于在到位画面中看清 J6 与销端之间的间距。
            viewer.cam.azimuth = 125.0
            draw_target(viewer, approach)
        viewer.sync()

        while viewer.is_running():
            frame_start = time.monotonic()
            was_reached = approach.reached
            for _ in range(steps_per_frame):
                approach.step()
            if approach.reached and not was_reached:
                report_arrival(approach)

            pos_error, rot_error = approach.pose_errors()
            status = "Holding" if approach.reached else "Approaching"
            # 到位后继续更新位置环，Viewer 保留在到位画面，直到手动关闭窗口。
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "J6 pre-approach\nPosition error\nRotation error",
                              f"{status}\n{pos_error * 1e3:.2f} mm\n{np.rad2deg(rot_error):.2f} deg"))
            viewer.sync()
            remaining = steps_per_frame * dt - (time.monotonic() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standoff", type=float, default=0.10, help="J6 距销端的目标距离（米，默认 0.10）")
    parser.add_argument("--duration", type=float, default=4.0, help="位置控制运动时长（秒，默认 4.0）")
    parser.add_argument("--headless", action="store_true", help="不打开 Viewer，到位后退出")
    args = parser.parse_args()

    models_dir = PROJECT_DIR / "models"
    if not all((models_dir / "jaka_zu7_meshes" / f"Link_{i}.STL").is_file() for i in range(7)):
        parser.error("缺少 Zu7 网格，请先运行 scripts/fetch_jaka_zu7_meshes.py。")

    try:
        model = mujoco.MjModel.from_xml_path(str(models_dir / "assembly_scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("approach_start").id)
        # 预接近时沿用插入阶段的三个初始锁止，让销保持在等待装配的构型。
        MujocoCoreLocks(model).apply_phase(data, AssemblyPhase.INSERT)
        approach = PinPreApproach(model, data, args.standoff, args.duration)
        print(f"J6 目标位置（基座系，m） {approach.target_pos.round(4)}，"
              f"距销端 {args.standoff * 1e3:.1f} mm。", flush=True)
        if args.headless:
            while not approach.reached:
                approach.step()
            report_arrival(approach)
        else:
            run_viewer(approach)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"预接近终止：{error}\n")


if __name__ == "__main__":
    main()
