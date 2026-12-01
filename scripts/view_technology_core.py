"""Open the technology core or the combined scene in the MuJoCo viewer."""

import argparse
from pathlib import Path

import mujoco
import mujoco.viewer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", action="store_true", help="show the Zu7 and technology core together")
    args = parser.parse_args()

    models_dir = Path(__file__).resolve().parents[1] / "models"
    model_path = models_dir / ("assembly_scene.xml" if args.assembly else "technology_core.xml")
    if args.assembly and not all(
        (models_dir / "jaka_zu7_meshes" / f"Link_{index}.STL").is_file() for index in range(7)
    ):
        parser.error("Zu7 meshes are missing. Run scripts/fetch_jaka_zu7_meshes.py first.")

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if args.assembly:
        # Show the inspection pose even when a link extends below the floor plane.
        model.opt.gravity[:] = 0
        floor = model.geom("floor")
        floor.contype[0] = 0
        floor.conaffinity[0] = 0
        floor.rgba[3] = 0.35
        mujoco.mj_resetDataKeyframe(model, data, model.key("inspection").id)
    mujoco.viewer.launch(model, data, show_left_ui=False, show_right_ui=True)


if __name__ == "__main__":
    main()
