"""Open the technology core in the interactive MuJoCo viewer."""

from pathlib import Path

import mujoco
import mujoco.viewer


def main() -> None:
    model_path = Path(__file__).resolve().parents[1] / "models" / "technology_core.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    mujoco.viewer.launch(model, show_left_ui=False, show_right_ui=True)


if __name__ == "__main__":
    main()
