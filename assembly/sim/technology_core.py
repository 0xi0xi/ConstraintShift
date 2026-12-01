"""Apply technology core joint locks to a MuJoCo simulation state."""

import mujoco

from ..task.state_machine import AssemblyPhase


_PHASE_LOCKS = {
    AssemblyPhase.INSERT: ("core_lock_slide_start", "core_lock_p_start", "core_lock_q_start"),
    AssemblyPhase.TRANSLATE: ("core_lock_p_start", "core_lock_q_start"),
    AssemblyPhase.ROTATE_P: ("core_lock_slide_end", "core_lock_q_start"),
    AssemblyPhase.ROTATE_Q: ("core_lock_slide_end", "core_lock_p_end"),
}


class MujocoCoreLocks:
    """Resolve lock IDs in a compiled model and apply them per MjData."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._phase_lock_ids = {
            phase: {model.equality(name).id for name in names}
            for phase, names in _PHASE_LOCKS.items()
        }
        self._lock_ids = set().union(*self._phase_lock_ids.values())

    def apply_phase(self, data: mujoco.MjData, phase: AssemblyPhase) -> None:
        """Set the core constraints for the next physics step."""
        if data.model is not self._model:
            raise ValueError("MjData must belong to the model used to resolve the core locks.")

        active_locks = self._phase_lock_ids[phase]
        for lock_id in self._lock_ids:
            data.eq_active[lock_id] = lock_id in active_locks
