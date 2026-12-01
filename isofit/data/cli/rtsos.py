"""
Downloads RTSOS from https://github.com/aoog-umbc/rtsos
"""

import logging
import os
import platform
import shutil
import subprocess
from pathlib import Path

import click

from isofit.data import env, shared
from isofit.data.download import (
    download_file,
    isUpToDateGithub,
    prepare_output,
    pullFromRepo,
    untar,
)

ESSENTIAL = False
CMD = "rtsos"
AUX_URL = "https://zenodo.org/records/17410093/files/RTSOS_data_v1.0_20251022.tar.gz?download=1"


Logger = logging.getLogger(__name__)


def precheck():
    """
    Checks if gfortran is installed before downloading SixS

    Returns
    -------
    True or None
        True if `gfortran --version` returns a valid response, None otherwise
    """
    missing = []

    # Check gfortran
    proc = subprocess.run(
        "gfortran --version",
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        missing.append("gfortran")

    # Check cmake
    proc = subprocess.run(
        "cmake --version", shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )

    if proc.returncode != 0:
        missing.append("cmake")

    # Check bash (git-bash on Windows provides bash)
    proc = subprocess.run(
        "bash --version", shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    if proc.returncode != 0:
        missing.append("bash")

    if not missing:
        return True

    print("Missing required tools for building 6S:")
    for m in missing:
        if m == "gfortran":
            print(" - gfortran: required Fortran compiler")
        elif m == "cmake":
            print(" - cmake: required build tool")
        elif m == "bash":
            print(" - bash: required shell (on Windows use Git Bash)")

    if platform.system() == "Windows":
        raise print("cmake intallation not implemented for windows via ISOFIT")
    else:
        print(
            "Please install the missing tools via your package manager (eg. apt, brew, yum)"
        )

    return


def make(directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE, debug=False):
    """
    Builds a 6S directory via make

    Parameters
    ----------
    directory : str
        6S directory to build

    Notes
    -----
    If on MacOS, executing the `make` command may fail if the user hasn't agreed to the
    Xcode and Apple SDKs license yet. In these cases, it may be required to run the
    following command in order to compile the program:
    $ sudo xcodebuild -license
    """
    # Update the makefile with recommended flags
    file = Path(directory) / "Makefile"
    patch_makefile(file)

    make = "make"
    if platform.system() == "Windows":
        make = "mingw32-make.exe"
        proc = subprocess.run(f"{make} --help", shell=True, stdout=subprocess.PIPE)
        if proc.returncode != 0:
            print(
                "MinGW64 (mingw) not found. On Windows install helpers via: isofit download windows --mingw"
            )

    kwargs = dict(
        shell=True,
        check=True,
        stdout=stdout,
        stderr=stderr,
        cwd=directory,
    )

    try:
        # Clean *.o files
        call = subprocess.run(f"{make} clean", **kwargs)

        # Build sixs
        call = subprocess.run(f"{make} -j {os.cpu_count()}", **kwargs)
        if debug:
            if call.stdout:
                print(f"stdout " + "-" * 32 + f"\n{call.stdout.decode()}")
            if call.stderr:
                print(f"stderr " + "-" * 32 + f"\n{call.stderr.decode()}")
    except subprocess.CalledProcessError as e:
        print(f"Building 6S via make failed, exit code: {e.returncode}")
        print(e.stderr)


def download(path=None, tag="latest", overwrite=False, debug_make=False, **_):
    """
    Downloads RTSOS from https://github.com/aoog-umbc/rtsos.
    Downloads Auxiliary data from https://zenodo.org/records/17410093

    Parameters
    ----------
    output : str | None
        Path to output as. If None, defaults to the ini path.
    overwrite : bool, default=False
        Overwrite an existing installation
    **_ : dict
        Ignores unused params that may be used by other validate functions. This is to
        maintain compatibility with other functions
    """
    if not precheck():
        print(
            "Skipping downloading 6S. Once above errors are corrected, retry via `isofit download sixs`"
        )
        return

    print("Downloading rtsos")

    output = prepare_output(path, env.rtsos, overwrite=overwrite)
    if not output:
        return

    avail = pullFromRepo("aoog-umbc", "rtsos", tag, output, overwrite=overwrite)
    aux_path = untar(download_file(AUX_URL, str(output / "aux_data.tar.gz")), "aux")

    # Move files from subdir to base dir for backwards compatibility
    # for path in (avail / "rtsos").iterdir():
    #     shutil.move(path, avail / path.name)

    print("Building via make")
    # make(avail, debug=debug_make)

    print(f"Done, now available at: {avail}")
