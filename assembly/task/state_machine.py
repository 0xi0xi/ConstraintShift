"""Assembly phase transitions driven by completion signals."""

from enum import Enum


class AssemblyPhase(str, Enum):
    INSERT = "insert"
    TRANSLATE = "translate"
    ROTATE_P = "rotate_p"
    ROTATE_Q = "rotate_q"


_NEXT_PHASE = {
    AssemblyPhase.INSERT: AssemblyPhase.TRANSLATE,
    AssemblyPhase.TRANSLATE: AssemblyPhase.ROTATE_P,
    AssemblyPhase.ROTATE_P: AssemblyPhase.ROTATE_Q,
}


class AssemblyStateMachine:
    """Track the active phase while the assembly loop evaluates completion."""

    def __init__(self) -> None:
        self.reset()

    @property
    def phase(self) -> AssemblyPhase:
        return self._phase

    @property
    def finished(self) -> bool:
        return self._finished

    def reset(self) -> None:
        self._phase = AssemblyPhase.INSERT
        self._finished = False

    def complete_phase(self, phase: AssemblyPhase) -> bool:
        """Accept a completion signal for the active phase and advance once."""
        if self._finished or phase != self._phase:
            return False

        if self._phase is AssemblyPhase.ROTATE_Q:
            self._finished = True
        else:
            self._phase = _NEXT_PHASE[self._phase]
        return True
