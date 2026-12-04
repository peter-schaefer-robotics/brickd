"""Fetch the pinned simulator and SO-101 kinematics assets on demand."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree

from huggingface_hub import snapshot_download

CACHE = Path(__file__).resolve().parents[1] / ".cache"
SIM_REPO = "lerobot/so101-tabletop-mujoco"
SIM_REVISION = "e68145d8bd793c27fa2c13e31369a616895c5acb"
SIM_CACHE = CACHE / "hub"
SIM_DIR = (
    SIM_CACHE / "models--lerobot--so101-tabletop-mujoco" / "snapshots" / SIM_REVISION
)
ARM_REVISION = "141aea7bcac2744d92998e30268c413202a56f96"
ARM_URL = (
    "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/"
    f"{ARM_REVISION}/Simulation/SO101"
)
URDF = CACHE / "so101-urdf" / ARM_REVISION / "so101_new_calib.urdf"


def fetch_arm_file(relative_path: str) -> None:
    destination = URDF.parent / relative_path
    if destination.is_file():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{ARM_URL}/{relative_path}", timeout=60) as response:
        content = response.read()

    # Publish complete files even if two experiments fetch at the same time.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    simulator = snapshot_download(
        SIM_REPO,
        revision=SIM_REVISION,
        cache_dir=SIM_CACHE,
        allow_patterns=[
            "*.py",
            "*.xml",
            "*.stl",
            "textures/*",
            "*.md",
            "*LICENSE",
            "*.txt",
        ],
    )
    fetch_arm_file(URDF.name)
    meshes = {node.attrib["filename"] for node in ElementTree.parse(URDF).iter("mesh")}
    for mesh in sorted(meshes):
        fetch_arm_file(mesh)
    print(f"Simulator: {simulator}")
    print(f"SO-101 URDF: {URDF}")


if __name__ == "__main__":
    main()
