import unittest
from math import pi
from pathlib import Path
from xml.etree import ElementTree

import mujoco

from assembly.sim.technology_core import MujocoCoreLocks
from assembly.task.state_machine import AssemblyPhase, AssemblyStateMachine


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "technology_core.xml"
SLIDE = "core_slide"
P_HINGE = "core_p_hinge"
Q_HINGE = "core_q_hinge"


class TechnologyCoreLocksTest(unittest.TestCase):
    def test_full_sequence_under_load(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(model)
        locks = MujocoCoreLocks(model)
        task = AssemblyStateMachine()
        stages = (
            (AssemblyPhase.INSERT, {SLIDE: 0.0, P_HINGE: 0.0, Q_HINGE: 0.0}),
            (AssemblyPhase.TRANSLATE, {P_HINGE: 0.0, Q_HINGE: 0.0}),
            (AssemblyPhase.ROTATE_P, {SLIDE: 0.100, Q_HINGE: 0.0}),
            (AssemblyPhase.ROTATE_Q, {SLIDE: 0.100, P_HINGE: pi / 2}),
        )
        open_travel = {
            AssemblyPhase.TRANSLATE: (SLIDE, 0.099),
            AssemblyPhase.ROTATE_P: (P_HINGE, pi / 2 - 0.01),
            AssemblyPhase.ROTATE_Q: (Q_HINGE, pi / 4),
        }

        self.assertFalse(task.complete_phase(AssemblyPhase.ROTATE_P))
        for phase, held_positions in stages:
            with self.subTest(phase=phase):
                self.assertIs(task.phase, phase)
                locks.apply_phase(data, task.phase)
                self.assertEqual(data.eq_active.sum(), len(held_positions))

                # Push every joint away from its locked position or along its open travel.
                for name, force in ((SLIDE, 20.0), (P_HINGE, 3.0), (Q_HINGE, 0.2)):
                    held_at_end = held_positions.get(name, 0.0) > 0.0
                    data.joint(name).qfrc_applied[0] = -force if held_at_end else force
                mujoco.mj_step(model, data, nstep=300)

                for name, target in held_positions.items():
                    self.assertAlmostEqual(data.joint(name).qpos[0], target, delta=0.0001)
                if phase in open_travel:
                    name, minimum = open_travel[phase]
                    self.assertGreater(data.joint(name).qpos[0], minimum)
                self.assertTrue(task.complete_phase(phase))
                self.assertFalse(task.complete_phase(phase))

        self.assertTrue(task.finished)
        self.assertFalse(any(warning.number for warning in data.warning))

        mujoco.mj_resetData(model, data)
        task.reset()
        locks.apply_phase(data, task.phase)
        self.assertIs(task.phase, AssemblyPhase.INSERT)
        self.assertFalse(task.finished)
        self.assertEqual(data.eq_active.sum(), 3)
        self.assertTrue(data.eq_active[model.equality("core_lock_slide_start").id])
        self.assertTrue(data.eq_active[model.equality("core_lock_p_start").id])
        self.assertTrue(data.eq_active[model.equality("core_lock_q_start").id])

    def test_other_constraints_and_simulation_states_are_isolated(self) -> None:
        tree = ElementTree.parse(MODEL_PATH)
        outside_constraint = ElementTree.Element(
            "joint", {"name": "other_lock", "joint1": Q_HINGE, "active": "true"}
        )
        tree.find("equality").insert(0, outside_constraint)
        model = mujoco.MjModel.from_xml_string(ElementTree.tostring(tree.getroot(), encoding="unicode"))
        locks = MujocoCoreLocks(model)
        first_run = mujoco.MjData(model)
        second_run = mujoco.MjData(model)
        other_lock = model.equality("other_lock").id

        locks.apply_phase(first_run, AssemblyPhase.INSERT)
        locks.apply_phase(first_run, AssemblyPhase.ROTATE_Q)
        self.assertTrue(first_run.eq_active[other_lock])
        self.assertEqual(first_run.eq_active.sum(), 3)
        self.assertEqual(second_run.eq_active.sum(), 1)
        self.assertEqual(model.eq_active0.sum(), 1)
