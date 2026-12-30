"""Restore only the upstream camera SDKs required by the full Linux build."""
import shutil
import subprocess
import tempfile
from pathlib import Path

REV = "42bbdb5e1f9f7203f207780f746e327568884986"
SOURCE = "https://github.com/Navigator-Vision-Algorithm-Team/RM_Vision_2027.git"
BASE = Path(__file__).resolve().parent
DIRS = ("io/hikrobot/lib", "io/mindvision/lib")


def main():
    with tempfile.TemporaryDirectory() as root:
        def git(*args):
            subprocess.run(["git", *args], cwd=root, check=True)

        git("init", "--quiet")
        git("remote", "add", "origin", SOURCE)
        git("sparse-checkout", "init", "--cone")
        git("sparse-checkout", "set", *DIRS)
        git("fetch", "--depth=1", "--filter=blob:none", "origin", REV)
        git("checkout", "--detach", "FETCH_HEAD")
        for folder in DIRS:
            shutil.copytree(Path(root)/folder, BASE/folder, dirs_exist_ok=True, symlinks=True)


if __name__ == "__main__":
    main()
