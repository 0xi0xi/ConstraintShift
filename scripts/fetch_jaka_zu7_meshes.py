"""Download the official Zu7 STL files used by the MJCF model."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


SOURCE = (
    "https://raw.githubusercontent.com/JAKARobotics/jaka_ros2/"
    "1d8279cd6e23a84c60232d9f806f84a93006f2fc/"
    "src/jaka_description/meshes/jaka_zu7_meshes/"
)
CHECKSUMS = (
    "5d1f37ad074187075e13de55293ed6d11b40501c519bbafc8a24c05ead7cc0ae",
    "c7400d6652f43ba013c37d17f4460b05bcc85110c7dd14444ae5106bf3916c01",
    "81dc924af245196a7a2cd5d0a2f2daf6094aa79ea9e752d0ff4d5e917949c10f",
    "abfb225a8055f7a6404c93b2a76b8bc99053e86cc0260516cdda4ce47bbe6527",
    "89ed196b1d963f7c598f49a69c33f42b73847eb50d18cda9a7b7e24c3754c455",
    "530d3491f436f89d6b5899322e24aaa795c1d72f2e28487963b248dd6de08c75",
    "a5dcaa0cea04f23a8179992102d95e7337db5e5bf308f867846761e91d79cbe6",
)


def main() -> None:
    mesh_dir = Path(__file__).resolve().parents[1] / "models" / "jaka_zu7_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=mesh_dir) as download_dir:
        for index, expected in enumerate(CHECKSUMS):
            mesh_path = mesh_dir / f"Link_{index}.STL"
            if mesh_path.is_file() and sha256(mesh_path.read_bytes()).hexdigest() == expected:
                continue

            with urlopen(SOURCE + mesh_path.name, timeout=45) as response:
                contents = response.read()
            if sha256(contents).hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {mesh_path.name}")

            downloaded = Path(download_dir) / mesh_path.name
            downloaded.write_bytes(contents)
            downloaded.replace(mesh_path)

    print(f"Zu7 meshes ready in {mesh_dir}")


if __name__ == "__main__":
    main()
