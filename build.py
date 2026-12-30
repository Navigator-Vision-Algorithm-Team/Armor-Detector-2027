"""Build the portable C++17 detector with a local compiler."""

import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def library(bootstrap=False):
    name = "seed" if bootstrap else "core"
    return ROOT / "armor" / (name + (".dll" if sys.platform == "win32" else ".so"))


if __name__ == "__main__":
    boot = "--bootstrap" in sys.argv
    flags = ["-std=c++17", "-O3", "-ffp-contract=fast", "-shared", "-DNDEBUG"]
    if platform.machine().lower() in ["amd64", "x86_64"]:
        flags += ["-mavx2", "-mfma"]
    if sys.platform == "win32":
        flags += ["-static", "-s"]
    else:
        flags += ["-fPIC"]
    if boot:
        flags += ["-DBOOTSTRAP"]
    subprocess.run(
        ["g++", *flags, "armor/core.cpp", "-o", str(library(boot))], cwd=ROOT, check=True
    )
