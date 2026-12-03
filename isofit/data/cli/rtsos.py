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
from isofit.data.download import download_file, prepare_output, pullFromRepo, untar

ESSENTIAL = False
CMD = "rtsos"
AUX_URL = "https://zenodo.org/records/17410093/files/RTSOS_data_v1.0_20251022.tar.gz?download=1"

RTSOS_CMAKE_ARGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_Fortran_FLAGS=-finit-logical=false",
]
RTSOS_EXECUTABLES = ("rtsos_rao_dg", "rtsos_GSFC_AC_LUT")


Logger = logging.getLogger(__name__)


def get_exe(path: str = None, version: bool = False) -> str:
    """
    Retrieves the rtsos executable paths

    Parameters
    ----------
    path : str, default=None
        rtsos directory path. If None, defaults to the ini sixs path

    Returns
    -------
    list(pathlib.Path | str)
        Either the rtsos executable as a pathlib object or the string rtsos version
    """
    if path is None:
        path = env.rtsos

    path = Path(path)

    exes = []
    exe_root = path / "build" / "bin"
    for exe in ["rtsos_rao_dg", "rtsos_GSFC_AC_LUT"]:
        exe_path = exe_root / exe
        assert exe_path.is_file(), f"Could not find {exe} executable"

        exes.append(str(exe_path))

    return exes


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

    # Check HDF5
    proc = subprocess.run(
        "h5dump --version",
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        missing.append("hdf5")

    proc = subprocess.run(
        "h5fc -showconfig",
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        missing.append("hdf5 fortran wrapper")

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
    Builds rtsos via cmake (Release, with ``RTSOS_CMAKE_ARGS``) and installs the
    executables into ``<directory>/build/bin``.

    Parameters
    ----------
    directory : str
        rtsos directory to build
    debug : bool, default=False
        Print the output of each cmake step

    Raises
    ------
    RuntimeError
        If a cmake step fails or an executable is missing afterwards.

    Notes
    -----
    TODO: OS-specific cmake particulars need to be worked out.
    This currently only works on MacOS for now with correctly installed cmake and hdf5.
    """
    directory = Path(directory)
    build = directory / "build"
    steps = [
        (["cmake", "-B", "build", *RTSOS_CMAKE_ARGS], directory),
        (["cmake", "--build", ".", "--parallel"], build),
        (["cmake", "--install", ".", "--prefix", "."], build),
    ]

    for cmd, cwd in steps:
        call = subprocess.run(cmd, cwd=cwd, stdout=stdout, stderr=stderr)
        if debug or call.returncode != 0:
            for name, out in (("stdout", call.stdout), ("stderr", call.stderr)):
                if out:
                    print(f"{name} " + "-" * 32 + f"\n{out.decode()}")
        if call.returncode != 0:
            raise RuntimeError(
                f"Building rtsos failed at `{' '.join(cmd)}` (exit code {call.returncode})"
            )

    missing = [e for e in RTSOS_EXECUTABLES if not (build / "bin" / e).is_file()]
    if missing:
        raise RuntimeError(f"rtsos build finished but {missing} not in {build / 'bin'}")


def download(path=None, tag="v1.1.0", overwrite=False, debug_make=False, **_):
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
            "Skipping downloading rtsos. Once above errors are corrected, retry via `isofit download rtsos`"
        )
        return

    print("Downloading rtsos")

    output = prepare_output(path, env.rtsos, overwrite=overwrite)
    if not output:
        return

    avail = pullFromRepo("aoog-umbc", "rtsos", tag, output, overwrite=overwrite)

    # TODO: Make the aux download optional contingent on flag or other
    aux_file_dir = Path(env["data"]) / "rtsos_aux_files"
    env.changeKey("rtsos-aux-files", str(aux_file_dir))

    # For now just check if dir exists
    if not aux_file_dir.is_dir():
        aux_path = untar(
            download_file(AUX_URL, str(output / "aux_data.tar.gz")), str(aux_file_dir)
        )

    print("Building via make")
    make(str(avail), debug=debug_make)

    env.changeKey("rtsos-rao-dg-exe", str(avail / "build" / "bin" / "rtsos_rao_dg"))

    env.changeKey(
        "rtsos-gsfc-ac-exe", str(avail / "build" / "bin" / "rtsos_GSFC_AC_LUT")
    )
    env.save(diff_only=True)
    print(f"Done, now available at: {avail}")


def update(check=False, **kwargs):
    """
    Checks for an update and executes a new download if it is needed

    Parameters
    ----------
    check : bool, default=False
        Just check if an update is available, do not download
    **kwargs : dict
        Additional key-word arguments to pass to download()
    """
    debug = kwargs.get("debug", print)
    if not validate(**kwargs):
        if not check:
            kwargs["overwrite"] = True
            debug("Executing update")
            download(**kwargs)
        else:
            debug(f"Please download the latest via `isofit download {CMD}`")


def validate(path=None, checkForUpdate=True, debug=print, error=print, **_):
    """
    Validates a rtsos installation

    Parameters
    ----------
    path : str, default=None
        Path to verify. If None, defaults to the ini path
    checkForUpdate : bool, default=True
        Checks for updates if the path is valid
    debug : function, default=print
        Print function to use for debug messages, eg. logging.debug
    error : function, default=print
        Print function to use for error messages, eg. logging.error
    **_ : dict
        Ignores unused params that may be used by other validate functions. This is to
        maintain compatibility with env.validate

    Returns
    -------
    bool
        True if valid, False otherwise
    """
    if path is None:
        path = env.rtsos

    debug(f"Verifying path for rtsos: {path}")

    path = Path(path)

    if not path.exists():
        error("[x] rtsos path does not exist")
        return False

    try:
        exe = get_exe(path)
    except FileNotFoundError:
        error("[x] Executables for monochromatic and LUT mode are missing.")
        return False

    debug("[OK] Path is valid")

    # Update ini if need be
    if not env.rtsos_aux_files:
        env.changeKey("rtsos-aux-files", str(Path(env.rtsos) / "aux_files"))

    if not env.rtsos_rao_dg_exe:
        env.changeKey(
            "rtsos-rao-dg-exe", str(Path(env.rtsos) / "build" / "bin" / "rtsos_rao_dg")
        )

    if not env.rtsos_gsfc_ac_exe:
        env.changeKey(
            "rtsos-gsfc-ac-exe",
            str(Path(env.rtsos) / "build" / "bin" / "rtsos_GSFC_AC_LUT"),
        )
    env.save(diff_only=True)
    return True


@shared.download.command(name=CMD)
@shared.path(help="Root directory to download rtsos to, ie. [path]/rtsos")
@shared.tag
@shared.overwrite
@shared.check
def download_cli(**kwargs):
    """\
    Downloads rtsos from https://github.com/aoog-umbc/rtsos/tree/main

    \b
    Run `isofit download paths` to see default path locations.
    There are two ways to specify output directory:
        - `isofit --path rtsos /path/rtsos download rtsos`: Override the ini file. This will save the provided path for future reference.
        - `isofit download rtsos --path /path/rtsos`: Temporarily set the output location. This will not be saved in the ini and may need to be manually set.
    It is recommended to use the first style so the download path is remembered in the future.
    """
    if kwargs.get("overwrite"):
        download(**kwargs)
    else:
        update(**kwargs)


@shared.validate.command(name=CMD)
@shared.path(help="Root directory to download rtsos to, ie. [path]/rtsos")
@shared.tag
def validate_cli(**kwargs):
    """\
    Validates the installation of sRTMnet as well as checks for updates
    """
    validate(**kwargs)
