import unittest
from pathlib import Path

import mujoco
import numpy as np

from assembly.control.position import PinPreApproach
from assembly.sim.technology_core import MujocoCoreLocks
from assembly.task.state_machine import AssemblyPhase


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
HAS_ZU7_MESHES = all((MODELS_DIR / "jaka_zu7_meshes" / f"Link_{i}.STL").is_file() for i in range(7))


@unittest.skipUnless(HAS_ZU7_MESHES, "Fetch the Zu7 meshes to run the combined scene tests.")
class PinPreApproachTest(unittest.TestCase):
    def test_default_motion_reaches_and_holds_in_front_of_pin(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "assembly_scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("approach_start").id)
        MujocoCoreLocks(model).apply_phase(data, AssemblyPhase.INSERT)
        initial_qpos = data.qpos.copy()
        approach = PinPreApproach(model, data, standoff_m=0.10, duration_s=4.0)
        np.testing.assert_array_equal(data.qpos, initial_qpos)

        # 有界步数可捕捉未置到位标志的问题，step() 同时检测运动中的机械臂接触。
        for _ in range(round(5.5 / model.opt.timestep)):
            approach.step()

        self.assertTrue(approach.reached)
        pin = data.site("core_pin_tip")
        flange = data.site("zu7_flange")
        pin_axis = pin.xmat.reshape(3, 3)[:, 0]
        np.testing.assert_allclose(flange.xpos - pin.xpos, 0.10 * pin_axis, atol=0.001)
        np.testing.assert_allclose(flange.xmat.reshape(3, 3)[:, 2], -pin_axis, atol=np.deg2rad(0.5))
        np.testing.assert_allclose(data.qvel[approach.dof_ids], 0.0, atol=0.01)
        for name in ("core_slide", "core_p_hinge", "core_q_hinge"):
            self.assertAlmostEqual(data.joint(name).qpos[0], 0.0, delta=1e-4)
