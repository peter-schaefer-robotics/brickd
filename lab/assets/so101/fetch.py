"""Fetch the pinned MuJoCo Menagerie SO-101 model, meshes and license."""

import argparse
import pathlib
import shutil
import subprocess
import tempfile

REPOSITORY = "https://github.com/google-deepmind/mujoco_menagerie.git"
REVISION = "79a68d43c43bf2a2b281495be4c0fe7759506db2"


def fetch(revision: str = REVISION) -> pathlib.Path:
    destination = pathlib.Path(__file__).resolve().parent / "menagerie"
    marker = destination / "REVISION"
    model = destination / "so101.xml"
    if destination.exists():
        if (
            model.is_file()
            and marker.is_file()
            and marker.read_text().strip() == revision
        ):
            return model
        raise FileExistsError(
            f"{destination} already contains a different asset checkout"
        )

    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        work = pathlib.Path(temporary)
        checkout = work / "repo"
        subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
        git = ["git", "-C", str(checkout)]
        subprocess.run([*git, "remote", "add", "origin", REPOSITORY], check=True)
        subprocess.run(
            [*git, "sparse-checkout", "set", "robotstudio_so101"], check=True
        )
        subprocess.run(
            [*git, "fetch", "--depth=1", "--filter=blob:none", "origin", revision],
            check=True,
        )
        subprocess.run([*git, "checkout", "--detach", "FETCH_HEAD"], check=True)
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        staged = work / "menagerie"
        shutil.copytree(checkout / "robotstudio_so101", staged)
        if (checkout / "LICENSE").is_file():
            shutil.copy2(checkout / "LICENSE", staged / "MENAGERIE_LICENSE")
        (staged / "REVISION").write_text(commit + "\n")
        staged.rename(destination)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default=REVISION)
    print(fetch(parser.parse_args().revision))
