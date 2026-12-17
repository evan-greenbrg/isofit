#
#  Copyright 2018 California Institute of Technology
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
# ISOFIT: Imaging Spectrometer Optimal FITting
# Author: Evan Greenberg, evan.greenberg@jpl.nasa.gov
#
from __future__ import annotations

import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
import zarr
from scipy.interpolate import PchipInterpolator
from scipy.special import expn

from isofit import ray
from isofit.atmosphere.atmosphere import BaseAtmosphere, Keys
from isofit.core import units
from isofit.core.common import json_load_ascii, load_esd
from isofit.data import env
from isofit.luts.writer import Writer

Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MieTable:
    """
    Fine and coarse aerosol optics from a GSFC_AC_LUT Mie table.

    Number concentrations are scaled so the total aerosol optical depth at
    ``aot_ref_um`` is 1. Phase matrices have shape (n_wl, n_angle, 6) with
    columns ``phase_matrix_elements``. ``fine_mode_fraction`` is the value
    RTSOS used (``AerosolFineModeFraction``): the configured one for model -1,
    the model's own otherwise.
    """

    wl_nm: np.ndarray
    scat_angle_deg: np.ndarray
    cext_f: np.ndarray
    csca_f: np.ndarray
    cext_c: np.ndarray
    csca_c: np.ndarray
    phmx_f: np.ndarray
    phmx_c: np.ndarray
    n_f: float
    n_c: float
    fine_mode_fraction: float

    def bulk_optics(self) -> dict:
        """
        Combine fine (_f) and coarse (_c) modes.

        Returns:
            ``tau`` (aerosol optical depth per unit AOT at the reference wavelength)
            ``ssa``  (single scattering albedo)
            ``phmx`` (scattering-weighted phase matrix).
        """
        ext_f, ext_c = self.n_f * self.cext_f, self.n_c * self.cext_c
        sca_f, sca_c = self.n_f * self.csca_f, self.n_c * self.csca_c
        sca = sca_f + sca_c
        fine_share = (sca_f / sca)[:, None, None]

        return {
            "tau": ext_f + ext_c,
            "ssa": sca / (ext_f + ext_c),
            "phmx": fine_share * self.phmx_f + (1.0 - fine_share) * self.phmx_c,
        }

    @staticmethod
    def concat(tables: list[MieTable]) -> MieTable:
        """
        Merge tables computed for different wavelengths of the same aerosol,
        sorted by wavelength.

        Raises
        ------
        ValueError
            If the tables differ in scattering angles, number concentrations
            (i.e. in the AOT normalization) or fine-mode fraction, or share a
            wavelength.
        """
        first = tables[0]
        for table in tables[1:]:
            if not np.array_equal(table.scat_angle_deg, first.scat_angle_deg):
                raise ValueError("Mie tables have different scattering angles")
            if not np.allclose(
                [table.n_f, table.n_c], [first.n_f, first.n_c], rtol=1e-6
            ):
                raise ValueError(
                    "Mie tables have different number concentrations "
                    "(AOT normalization)"
                )
            if not np.isclose(
                table.fine_mode_fraction, first.fine_mode_fraction, rtol=1e-6
            ):
                raise ValueError("Mie tables have different fine-mode fractions")

        wl_nm = np.concatenate([table.wl_nm for table in tables])
        if np.unique(wl_nm).size != wl_nm.size:
            raise ValueError("Mie tables share wavelengths")
        order = np.argsort(wl_nm)

        def cat(name):
            return np.concatenate([getattr(table, name) for table in tables])[order]

        return replace(
            first,
            wl_nm=wl_nm[order],
            cext_f=cat("cext_f"),
            csca_f=cat("csca_f"),
            cext_c=cat("cext_c"),
            csca_c=cat("csca_c"),
            phmx_f=cat("phmx_f"),
            phmx_c=cat("phmx_c"),
        )

    def contains(self, wl_nm: np.ndarray) -> np.ndarray:
        """Boolean mask: which of ``wl_nm`` are in the table (rtol 1e-5)."""
        wl_nm = np.atleast_1d(np.asarray(wl_nm, dtype=float))
        return np.isclose(wl_nm[:, None], self.wl_nm[None, :], rtol=1e-5, atol=0.0).any(
            axis=1
        )

    def select(self, wl_nm: np.ndarray) -> MieTable:
        """Subset to the given wavelengths (must be present in the table)."""
        idx = np.array([np.argmin(np.abs(self.wl_nm - wl)) for wl in wl_nm])

        if not np.allclose(self.wl_nm[idx], wl_nm, rtol=1e-5):
            raise ValueError("Requested wavelengths are not in the Mie table")

        return replace(
            self,
            wl_nm=self.wl_nm[idx],
            cext_f=self.cext_f[idx],
            csca_f=self.csca_f[idx],
            cext_c=self.cext_c[idx],
            csca_c=self.csca_c[idx],
            phmx_f=self.phmx_f[idx],
            phmx_c=self.phmx_c[idx],
        )

    def aerosol_modes(
        self, wl_nm: np.ndarray, ref_nm: float, angstrom_nm: tuple[float, float]
    ) -> AerosolModes:
        """
        Each mode's optics on ``wl_nm`` per unit of its own optical depth at
        ``ref_nm``, and the Angstrom exponent of each mode between
        ``angstrom_nm``. The table must hold all these wavelengths. A mode
        without extinction at ``ref_nm`` gets zero optical depth.
        """
        ref = self.select([ref_nm])
        table = self.select(wl_nm)
        pair = self.select(list(angstrom_nm))

        def ratio(numerator, denominator):
            numerator = np.asarray(numerator, dtype=float)
            if np.ndim(denominator) == 0:
                return (
                    numerator / denominator
                    if denominator > 0
                    else np.zeros_like(numerator)
                )
            safe = np.where(denominator > 0, denominator, 1.0)
            return np.where(denominator > 0, numerator / safe, 0.0)

        def angstrom(cext):
            if not np.all(cext > 0):
                return float("nan")
            return float(
                -np.log(cext[0] / cext[1]) / np.log(angstrom_nm[0] / angstrom_nm[1])
            )

        ext_f, ext_c = self.n_f * ref.cext_f[0], self.n_c * ref.cext_c[0]
        return AerosolModes(
            wl_nm=table.wl_nm,
            angle_deg=self.scat_angle_deg,
            tau_f=ratio(table.cext_f, ref.cext_f[0]),
            tau_c=ratio(table.cext_c, ref.cext_c[0]),
            ssa_f=ratio(table.csca_f, table.cext_f),
            ssa_c=ratio(table.csca_c, table.cext_c),
            phmx_f=table.phmx_f,
            phmx_c=table.phmx_c,
            native_fine_share=float(ext_f / (ext_f + ext_c)),
            fine_mode_fraction=self.fine_mode_fraction,
            angstrom_nm=tuple(float(wl) for wl in angstrom_nm),
            angstrom_f=angstrom(pair.cext_f),
            angstrom_c=angstrom(pair.cext_c),
        )


@dataclass(frozen=True)
class AerosolModes:
    """
    Fine (_f) and coarse (_c) aerosol optics on the RT wavelengths, each mode
    per unit of its own optical depth at the reference wavelength (550 nm),
    so that any pair of mode optical depths can be mixed.

    tau_f, tau_c : (n_wl,) optical depth per unit mode optical depth at 550 nm
    ssa_f, ssa_c : (n_wl,) single-scattering albedo of each mode
    phmx_f, phmx_c : (n_wl, n_angle, 6) phase matrices, ``phase_matrix_elements``
    native_fine_share : fine share of the Mie table's own optical depth at
        550 nm (how an AOT550 is split between the modes)
    fine_mode_fraction : the Mie table's ``AerosolFineModeFraction``
    angstrom_f, angstrom_c : Angstrom exponent of each mode between
        ``angstrom_nm``
    """

    wl_nm: np.ndarray
    angle_deg: np.ndarray
    tau_f: np.ndarray
    tau_c: np.ndarray
    ssa_f: np.ndarray
    ssa_c: np.ndarray
    phmx_f: np.ndarray
    phmx_c: np.ndarray
    native_fine_share: float
    fine_mode_fraction: float
    angstrom_nm: tuple[float, float]
    angstrom_f: float
    angstrom_c: float

    def split(self, aot550: float) -> tuple[float, float]:
        """Fine and coarse optical depths at 550 nm of a total ``aot550``,
        in the Mie table's own proportion."""
        return self.native_fine_share * aot550, (1.0 - self.native_fine_share) * aot550

    def optics(self, aot_fine: float, aot_coarse: float) -> dict:
        """
        Column aerosol optics for mode optical depths ``aot_fine`` and
        ``aot_coarse`` at 550 nm, per RT wavelength:

            tau = tau_f + tau_c
            ssa = (ssa_f tau_f + ssa_c tau_c) / tau
            phmx = (ssa_f tau_f P_f + ssa_c tau_c P_c) / (ssa_f tau_f + ssa_c tau_c)

        With no aerosol, tau is 0 and ssa and phmx are the fine mode's (unused).
        """
        tau_f, tau_c = aot_fine * self.tau_f, aot_coarse * self.tau_c
        sca_f, sca_c = self.ssa_f * tau_f, self.ssa_c * tau_c
        tau, sca = tau_f + tau_c, sca_f + sca_c
        scattering = sca > 0
        ssa = np.where(tau > 0, sca / np.where(tau > 0, tau, 1.0), self.ssa_f)
        fine_share = np.where(scattering, sca_f / np.where(scattering, sca, 1.0), 1.0)[
            :, None, None
        ]
        return {
            "tau": tau,
            "ssa": ssa,
            "phmx": fine_share * self.phmx_f + (1.0 - fine_share) * self.phmx_c,
        }

    def check_split(self) -> None:
        """
        Raise if the two modes cannot be set independently: one has no
        extinction at 550 nm, or both have the same optics.
        """
        if not 0.0 < self.native_fine_share < 1.0:
            raise ValueError(
                "the Mie table has no extinction at 550 nm in one mode "
                f"(fine share {self.native_fine_share:g}); fine and coarse optical "
                "depths cannot be set separately"
            )
        if np.allclose(self.tau_f, self.tau_c, rtol=1e-6, atol=0.0) and np.allclose(
            self.phmx_f, self.phmx_c, rtol=1e-6, atol=0.0
        ):
            raise ValueError(
                "the Mie table's fine and coarse modes have the same optics; fine "
                "and coarse optical depths cannot be set separately"
            )


@dataclass(frozen=True)
class AtmosphereProfile:
    """
    AFGL-format atmosphere profile, sorted by increasing altitude.
    Number densities in molecules cm-3.
    """

    z_km: np.ndarray
    p_mb: np.ndarray
    t_k: np.ndarray
    n_air: np.ndarray
    n_o3: np.ndarray
    n_o2: np.ndarray
    n_h2o: np.ndarray
    n_co2: np.ndarray
    n_no2: np.ndarray


class GasFile:
    """
    The gas absorption file, opened read-only and checked: a Zarr v3 store
    with one wavelength grid at the root (nm, ascending) and one group per
    absorber. Each group's ``form`` says how it is evaluated (``lbl_table``,
    ``mtckd``, ``cia`` or ``quadratic_t``).

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a Zarr store.
    ValueError
        If the schema version or a group's form is unknown.
    """

    schema_version = "1.0"
    forms = ("lbl_table", "mtckd", "cia", "quadratic_t")

    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / "zarr.json").is_file():
            raise FileNotFoundError(
                f"Gas file {self.path} not found (expected a Zarr store: a "
                "directory holding zarr.json)"
            )
        self.root = zarr.open_group(self.path, mode="r")
        version = self.root.attrs.get("schema_version")
        if version != self.schema_version:
            raise ValueError(
                f"{self.path}: schema_version {version!r}, expected "
                f"{self.schema_version!r}"
            )
        self.groups = dict(sorted(self.root.groups(), key=lambda item: item[0]))
        for name, group in self.groups.items():
            form = group.attrs.get("form")
            if form not in self.forms:
                raise ValueError(f"{self.path}: group {name} has unknown form {form!r}")
        self.wl_nm = np.asarray(self.root["wavelength_nm"][...], dtype=float)

    @property
    def source(self) -> str:
        """Identity recorded in the files derived from it: name and creation time."""
        return f"{self.path.name} {self.root.attrs.get('created_utc', '')}"

    def provenance(self) -> dict:
        """File name, schema version, HITRAN edition, generator, creation time, licence."""
        editions = sorted(
            {
                str(group.attrs["edition"])
                for group in self.groups.values()
                if "edition" in group.attrs
            }
        )
        attrs = self.root.attrs
        return {
            "gas_file": self.path.name,
            "schema_version": attrs.get("schema_version"),
            "edition": ", ".join(editions),
            "generator": attrs.get("generator"),
            "created_utc": attrs.get("created_utc"),
            "licence": attrs.get("licence"),
        }

    def index(self, wl_nm: np.ndarray) -> np.ndarray:
        """
        Indices of ``wl_nm`` in the file's grid.

        Raises
        ------
        ValueError
            If a wavelength is not exactly a value of the grid.
        """
        wl_nm = np.asarray(wl_nm, dtype=float)
        idx = np.searchsorted(self.wl_nm, wl_nm)
        on_grid = idx < self.wl_nm.size
        on_grid[on_grid] = self.wl_nm[idx[on_grid]] == wl_nm[on_grid]
        if not on_grid.all():
            raise ValueError(
                f"{int((~on_grid).sum())} wavelengths are not on the grid of {self.path}"
            )
        return idx


@dataclass(frozen=True)
class LayerOptics:
    """
    Optics of the RT layers at one wavelength, surface up: total optical depth
    ``tau`` and single-scattering albedo ``ssa`` (n_layer), phase matrix ``phmx``
    (n_layer, n_angle, 6) in ``phase_matrix_elements`` order.
    """

    tau: np.ndarray
    ssa: np.ndarray
    phmx: np.ndarray


@dataclass(frozen=True)
class SoSOutput:
    """
    One parsed ``rtsos_rao_dg`` output file. Detectors in file order (top
    down), sun angles in ``sosi.amu`` order.

    mu0 : (n_sun,) cosine of the solar zenith angle (positive)
    e_down, e_up : (n_det, n_sun) downward / upward irradiance at each detector
        (sun irradiance pi on a surface normal to the beam)
    stokes : (n_det, n_sun, n_view, n_azimuth, 4) radiance I, Q, U, V
    """

    mu0: np.ndarray
    e_down: np.ndarray
    e_up: np.ndarray
    stokes: np.ndarray


class RtsosKeys(Keys):
    """LUT variables: ISOFIT's, plus the polarized path terms, the Q the
    surface term picks up on its way to the sensor (``transm_up_Q``), and its
    coupled radiance (``tot-difQ``)."""

    alldim = {
        **Keys.alldim,
        "rhoatm_Q": np.nan,
        "rhoatm_U": np.nan,
        "transm_up_Q": np.nan,
        "tot-difQ": np.nan,
    }


class AerosolOpticalProperties:
    """
    Mixin: aerosol optics from Mie tables built with ``rtsos_GSFC_AC_LUT``
    (parallel, resumable, growing). No ``__init__``; constants are
    class attributes. ``build_mie_table`` needs ``n_cores`` on the host.
    """

    # AOD reference wavelength (um)
    aot_ref_um = 0.55

    # Wavelengths (nm) of each mode's Angstrom exponent (as AERONET)
    angstrom_nm = (440.0, 870.0)

    # Allowed deviation of the Mie-table aerosol optical depth from 1
    aot_ref_tol = 1e-3

    gsfc_mie_input_template = textwrap.dedent(
        """\
        {n_wl}  # NWV
        {aot_ref_um}  # WAVELENGTH_MICRON_REF
        {band_file}  # CFILE_INSTRUMENT (relative to aux_dir)
        {aux_dir}  # aux_dir
        {gas_dir}  # atmos_dir
        {mie_dir}  # Mie_Database_Dir
        1  # MIE_TABLE_CAL: compute and store Mie tables only, no RT
        {aerosol_model}  # IAEROSOL
        {fmf}  # AeroFMF
        {rh}  # RH
        0.0  # WNDSPD (unused)
        0.0  # THETA0 (unused)
        1.0  # TAU_REF (forced to 1 in Mie-table mode)
        1013.25  # PRESSURE_SURFACE mb (unused)
        1.0  # H2O_COLUMN cm (unused)
        300.0  # OZONE_COLUMN DU (unused)
        0  # whitecap flag (unused)
        2  # I_SURFACE_ROUGHNESS_PARA (unused)
        0  # DIFFUSE_TRANSMITTANCE (unused)
        0  # SPHERICAL_SHELL_CORRECTION (unused)
        {profile_file}  # CFILE_AP
        gsfc_unused_output.h5  # OUTFILE (not written in Mie-table mode)
        """
    )

    # Combined Mie table in each aerosol folder under sim_path/mie/
    mie_table_file = "mie_table.h5"

    # Folder per aerosol (under sim_path/mie, runs and sphalb)
    aerosol_folder = "model{aerosol_model}_fmf{fmf:.2f}_rh{rh:.2f}"

    @classmethod
    def write_mie_input(
        cls,
        run_dir: Path,
        gas_dir: Path,
        profile_file: str,
        wl_nm: np.ndarray,
        aerosol_model: int,
        fmf: float,
        rh: float,
    ) -> Path:
        """
        Band file and input file for one GSFC_AC_LUT Mie-table run in ``run_dir``.
        ``profile_file`` is the bare AFGL file name (RTSOS reads it from
        ``gas_dir/atmmod/``).

        RTSOS opens the band file as ``aux_dir + '/' + CFILE_INSTRUMENT`` and
        writes the table into ``Mie_Database_Dir``, so both point at ``run_dir``
        (in Mie-table mode with models <= 20, aux_dir is used for nothing else).

        Returns
        -------
        Path
            The input file.
        """
        run_dir.mkdir(parents=True, exist_ok=True)

        band_file = run_dir / "rt_bands.txt"
        lines = ["index wl_um unused unused unused rayleigh_od depolarization"]
        lines += [
            f"{i:4d} {wl / 1000.0:.6f} 0.0 0.0 0.0 0.0 0.0"
            for i, wl in enumerate(wl_nm, start=1)
        ]
        band_file.write_text("\n".join(lines) + "\n")

        inp = run_dir / "gsfc_mie.inp"
        inp.write_text(
            cls.gsfc_mie_input_template.format(
                n_wl=len(wl_nm),
                aot_ref_um=cls.aot_ref_um,
                band_file=band_file.name,
                aux_dir=run_dir,
                gas_dir=gas_dir,
                mie_dir=run_dir,
                aerosol_model=aerosol_model,
                fmf=fmf,
                rh=rh,
                profile_file=profile_file,
            )
        )
        return inp

    def build_mie_table(
        self,
        gas_dir: Path,
        profile_file: str,
        mie_dir: Path,
        prebuilt_table: Path | None,
        wl_nm: np.ndarray,
        aerosol_model: int,
        fmf: float,
        rh: float,
    ) -> AerosolModes:
        """
        Use rtsos_GSFC_AC_LUT to build the mie table and aerosol optical properties.

        The table covers ``wl_nm`` plus the AOD reference wavelength, so the
        normalization (total-column extinction = 1 at ``aot_ref_um``, ISOFIT's
        AOT550 definition) can be checked and each mode normalized there, and
        the ``angstrom_nm`` wavelengths. Returns each mode's optics on ``wl_nm``.

        The table is computed in parallel and stitched together. If a run stops
        mid-execution, the parts can be picked up and completed. Partial tables
        will be deleted after stitching and completion.

        TODO: Check the behavior of passing in a prebuilt mie_table.h5

        TODO: Depending on the aerosol model, fine and coarse fractions cannot
        be cleanly separated; the workaround here needs to be checked.
        """
        ref_nm = units.micron_to_nm(self.aot_ref_um)
        mie_wl = np.unique(np.concatenate([wl_nm, [ref_nm], self.angstrom_nm]))

        model_dir = mie_dir / self.aerosol_folder.format(
            aerosol_model=aerosol_model, fmf=fmf, rh=rh
        )
        table = model_dir / self.mie_table_file  # this run's table; always written here
        source = prebuilt_table  # optional starting point; only read

        if table.is_file():
            mie = self.read_mie_table(table)
        elif source:
            Logger.info(f"Starting from Mie table {source}")
            mie = self.read_mie_table(Path(source))
        else:
            mie = None
        missing = mie_wl if mie is None else mie_wl[~mie.contains(mie_wl)]

        # Only run for wavelengths the table doesn't have
        if missing.size:
            # Used cores can't be larger than number of wavelengths
            n_parts = max(1, min(self.n_cores, missing.size))
            planned = {
                model_dir / f"part{i:02d}": missing[i::n_parts] for i in range(n_parts)
            }

            # Parts from a run with more cores
            for part in model_dir.glob("part*"):
                if part not in planned:
                    shutil.rmtree(part)

            # Reuse finished parts of an interrupted build; clear the rest
            # (RTSOS stops if a table exists)
            inputs = []
            for part, wl in planned.items():
                if not self.mie_part_complete(part, wl):
                    shutil.rmtree(part, ignore_errors=True)
                    inputs.append(
                        self.write_mie_input(
                            part, gas_dir, profile_file, wl, aerosol_model, fmf, rh
                        )
                    )

            Logger.info(
                f"Building Mie table for {missing.size} of {mie_wl.size} "
                f"wavelengths on {n_parts} cores"
            )
            if inputs:
                # Resolve the executable here: workers may not see the same ini
                runner = ray.put(run_executable)
                exe = Path(env["rtsos-gsfc-ac-exe"])
                jobs = [run_mie_part.remote(runner, exe, inp) for inp in inputs]
                ray.get(jobs)

            parts = list(planned)
            tables = [] if mie is None else [mie]
            for part in parts:
                found = sorted(part.glob("PHMX_*.h5"))
                if len(found) != 1:
                    raise RuntimeError(
                        f"Expected one Mie table in {part}, found {len(found)}; "
                        "see log"
                    )
                tables.append(self.read_mie_table(found[0]))
            mie = MieTable.concat(tables)

            self.write_mie_table(mie, table)
            for part in parts:
                shutil.rmtree(part)
            Logger.info(f"Mie table written to {table}")
        elif not table.is_file():
            # mie_table_file covers everything: copy it as this run's table
            self.write_mie_table(mie, table)
            Logger.info(f"Mie table {source} copied to {table}")
        else:
            Logger.info(f"Reusing Mie table {table}")

        tau_ref = mie.select([ref_nm]).bulk_optics()["tau"][0]
        if abs(tau_ref - 1.0) > self.aot_ref_tol:
            raise RuntimeError(f"Mie table AOD at {ref_nm:.0f} nm is {tau_ref:.6f}")

        return mie.aerosol_modes(wl_nm, ref_nm, self.angstrom_nm)

    @classmethod
    def mie_part_complete(cls, part: Path, wl_nm: np.ndarray) -> bool:
        """
        True if ``part`` holds exactly one readable Mie table covering exactly
        ``wl_nm`` (a finished run of the planned wavelength group).
        """
        found = sorted(part.glob("PHMX_*.h5"))
        if len(found) != 1:
            return False
        try:
            mie = cls.read_mie_table(found[0])
        except (OSError, KeyError):  # damaged or incomplete file
            return False
        return mie.wl_nm.shape == wl_nm.shape and np.allclose(
            mie.wl_nm, wl_nm, rtol=1e-5
        )

    @staticmethod
    def read_mie_table(path: Path) -> MieTable:
        """
        Read a Mie table written by ``rtsos_GSFC_AC_LUT`` (MIE_TABLE_CAL=1).

        Fortran writes PHMXf/PHMXc as (NWV, NANG, 6) in column-major order, so
        h5py returns (6, NANG, NWV); they are transposed back here.

        Raises
        ------
        KeyError
            If the table has no ``AerosolFineModeFraction`` (a combined table
            written before it was read; delete it to rebuild).
        ValueError
            If ``AerosolFineModeFraction`` holds more than one value.
        """
        with h5py.File(path, "r") as h5:

            def arr(key):
                return np.asarray(h5[key][()], dtype=float)

            if "AerosolFineModeFraction" not in h5:
                raise KeyError(
                    f"{path} has no AerosolFineModeFraction; delete it to rebuild"
                )
            fine_mode_fraction = np.unique(arr("AerosolFineModeFraction"))
            if fine_mode_fraction.size != 1:
                raise ValueError(
                    f"{path}: AerosolFineModeFraction holds {fine_mode_fraction.size} "
                    "different values, expected one"
                )

            return MieTable(
                wl_nm=arr("WV") * 1000.0,
                scat_angle_deg=arr("SCAT_ANG"),
                cext_f=arr("CEXTf"),
                csca_f=arr("CSCATf"),
                cext_c=arr("CEXTc"),
                csca_c=arr("CSCATc"),
                phmx_f=arr("PHMXf").T,
                phmx_c=arr("PHMXc").T,
                n_f=float(arr("AerosolNumberConcentration_f").ravel()[0]),
                n_c=float(arr("AerosolNumberConcentration_c").ravel()[0]),
                fine_mode_fraction=float(fine_mode_fraction[0]),
            )

    @staticmethod
    def write_mie_table(mie: MieTable, path: Path) -> None:
        """
        Write a Mie table in the layout of the tables ``rtsos_GSFC_AC_LUT``
        writes (the datasets ``read_mie_table`` uses), so ``read_mie_table``
        reads both. Written to a temporary file and renamed, so an interrupted
        write never leaves a partial table at ``path``.
        """
        tmp = path.with_name(path.name + ".tmp")
        path.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(tmp, "w") as h5:
            h5["WV"] = mie.wl_nm / 1000.0
            h5["SCAT_ANG"] = mie.scat_angle_deg
            h5["CEXTf"], h5["CSCATf"] = mie.cext_f, mie.csca_f
            h5["CEXTc"], h5["CSCATc"] = mie.cext_c, mie.csca_c
            # (n_wl, n_angle, 6) stored as RTSOS does, column-major
            h5["PHMXf"] = mie.phmx_f.T
            h5["PHMXc"] = mie.phmx_c.T
            h5["AerosolNumberConcentration_f"] = [mie.n_f]
            h5["AerosolNumberConcentration_c"] = [mie.n_c]
            h5["AerosolFineModeFraction"] = [mie.fine_mode_fraction]
        tmp.replace(path)


class RayleighOpticalProperties:
    """
    Mixin: Rayleigh optics of air (Bodhaine et al. 1999; Hansen & Travis 1974).
    No ``__init__``; constants are class attributes, overridden by subclassing.
    """

    # Rayleigh scattering constants (Bodhaine et al. 1999)
    # CO2 in the refractive index and molar mass of air
    rayleigh_co2_ppm = 420.0
    # latitude for gravity
    rayleigh_latitude_deg = 45.0
    # mol-1
    avogadro = 6.02214076e23
    # molecules cm-3 at 288.15 K, 1013.25 hPa
    air_density_ref = 2.546899e19

    @classmethod
    def rayleigh_king_factor(cls, wl_nm: np.ndarray) -> np.ndarray:
        """
        King factor of air (Bodhaine et al. 1999): N2 and O2 from Bates (1984),
        Ar 1.00, CO2 1.15, weighted by volume.
        """
        inv_wl2 = units.nm_to_micron(wl_nm) ** -2

        # Bodhaine et al. (1999) Eq. (5)
        f_n2 = 1.034 + 3.17e-4 * inv_wl2

        # Bodhaine et al. (1999) Eq. (6)
        f_o2 = 1.096 + 1.385e-3 * inv_wl2 + 1.448e-4 * inv_wl2**2

        co2 = cls.rayleigh_co2_ppm * 1e-4  # percent by volume

        # Bodhaine et al. (1999) Eq. (23)
        return (78.084 * f_n2 + 20.946 * f_o2 + 0.934 * 1.00 + co2 * 1.15) / (
            78.084 + 20.946 + 0.934 + co2
        )

    @classmethod
    def rayleigh_cross_section(cls, wl_nm: np.ndarray) -> np.ndarray:
        """
        Rayleigh scattering cross section of air per molecule (cm2), Bodhaine
        et al. (1999): refractive index of air with 300 ppm CO2 (Peck & Reeder
        1972), scaled to ``rayleigh_co2_ppm``, and the King factor.
        """
        wl_um = units.nm_to_micron(wl_nm)
        inv_wl2 = wl_um**-2

        # Peck and Reeder's (1972) formula
        # for the refractive index of dry air with 300 ppm CO2 concentration
        # Bodhaine et al. (1999) Eq. (18)
        n300 = 1.0 + 1e-8 * (
            8060.51 + 2480990.0 / (132.274 - inv_wl2) + 17455.7 / (39.32957 - inv_wl2)
        )
        # Bodhaine et al. (1999) Eq. (19)
        refr_index = 1.0 + (n300 - 1.0) * (
            1.0 + 0.54 * (cls.rayleigh_co2_ppm * 1e-6 - 0.0003)
        )
        wl_cm = wl_um * 1e-4

        # Bodhaine et al. (1999) Eq. (22)
        return (
            24.0
            * np.pi**3
            * (refr_index**2 - 1.0) ** 2
            / (wl_cm**4 * cls.air_density_ref**2 * (refr_index**2 + 2.0) ** 2)
            * cls.rayleigh_king_factor(wl_nm)
        )

    @staticmethod
    def gravity(z_km: np.ndarray, latitude_deg: float) -> np.ndarray:
        """
        Gravity (cm s-2) at altitude and latitude, as in Bodhaine et al. (1999).
        The formula takes altitude in metres.
        """
        cos_2lat = np.cos(np.radians(2.0 * latitude_deg))

        # Bodhaine et al. (1999) Eq. (11)
        g0 = 980.6160 * (1.0 - 0.0026373 * cos_2lat + 0.0000059 * cos_2lat**2)
        z_m = np.asarray(z_km, dtype=float) * 1e3  # m

        # Bodhaine et al. (1999) Eq. (10)
        return (
            g0
            - (3.085462e-4 + 2.27e-7 * cos_2lat) * z_m
            + (7.254e-11 + 1.0e-13 * cos_2lat) * z_m**2
            - (1.517e-17 + 6e-20 * cos_2lat) * z_m**3
        )

    @classmethod
    def rayleigh_layer_tau(
        cls,
        layers: AtmosphereProfile,
        wl_nm: np.ndarray,
    ) -> np.ndarray:
        """
        Rayleigh optical depth per layer, shape (n_layer, n_wl), layers from the
        surface up: cross section times the hydrostatic air column of each layer,
        N_A dp / (m_air g), with g at the layer's mid-altitude.

        Following Bodhaine et al. (1999) Eq. (25)
        """
        m_air = 15.0556 * cls.rayleigh_co2_ppm * 1e-6 + 28.9595  # g mol-1
        dp = -np.diff(layers.p_mb) * 1e3  # dyn cm-2
        z_mid = 0.5 * (layers.z_km[:-1] + layers.z_km[1:])
        column = (
            dp * cls.avogadro / (m_air * cls.gravity(z_mid, cls.rayleigh_latitude_deg))
        )
        sigma = cls.rayleigh_cross_section(wl_nm)

        return column[:, None] * sigma[None, :]

    @staticmethod
    def rayleigh_depolarization(king: np.ndarray) -> np.ndarray:
        """
        Depolarization factor from the King factor: 6(F - 1) / (3 + 7F).
        See Eq. (22) in Bodhaine et al. (1999).
        """
        king = np.asarray(king, dtype=float)
        return (6.0 * king - 6.0) / (3.0 + 7.0 * king)

    @staticmethod
    def rayleigh_phase_matrix(angle_deg: np.ndarray, depol: np.ndarray) -> np.ndarray:
        """
        Rayleigh phase matrix with depolarization (Hansen & Travis 1974), shape
        (n_wl, n_angle, 6) in ``phase_matrix_elements`` order. P11 averages to 1
        over the sphere; P12 is negative (same convention as the Mie tables).

        See Hansen & Travis (1974) Eqs. (2.14 - 2.16)
        """
        cos_angle = np.cos(np.radians(angle_deg))[None, :]
        depolarization = np.asarray(depol, dtype=float)[:, None]
        delta = (1.0 - depolarization) / (1.0 + depolarization / 2.0)
        delta_p = (1.0 - 2.0 * depolarization) / (1.0 - depolarization)
        p11 = delta * 0.75 * (1.0 + cos_angle**2) + (1.0 - delta)
        p22 = delta * 0.75 * (1.0 + cos_angle**2)
        p33 = delta * 1.5 * cos_angle
        p44 = delta * delta_p * 1.5 * cos_angle
        p12 = -delta * 0.75 * (1.0 - cos_angle**2)
        p34 = np.zeros_like(p11)
        return np.stack([p11, p22, p33, p44, p12, p34], axis=-1)


class GasOpticalProperties:
    """
    Mixin: gas absorption from the gas file (``GasFile``), applied outside
    the RT: the RT runs are gas-free and gas transmittance factors are
    multiplied onto their results afterwards. O3 and NO2 come from RTSOS's
    quadratic-temperature files where the gas file has no group for them.
    No ``__init__``; constants are class attributes.

    Units: wavelength nm, pressure Pa, temperature K, number density m-3,
    cross section m2 per molecule, absorption coefficient m-1.
    """

    # Each sensor band uses the fine grid within this many FWHM of its centre
    band_window_fwhm = 2.0

    # Fine-grid points evaluated at once in the gas stage (bounds memory per task)
    gas_span_points = 1 << 15

    # Molar mass of water (g mol-1)
    m_h2o = 18.015

    # mol-1
    avogadro = 6.02214076e23

    # J K-1
    boltzmann = 1.380649e-23

    # Volume mixing ratios (mol mol-1) of absorbers the profiles lack, constant with height
    constant_vmr = {"CO": 0.10e-6, "N2O": 0.33e-6}

    # Volume fractions of dry air: O2 for its lines and collision-induced
    # absorption, N2 as the collision partner
    dry_air_fraction = {"O2": 0.2095, "N2": 0.7808}

    # Gas file name per (H2O column, surface elevation)
    gas_run_name = "h2o{h2o:.4f}_elev{surface_elevation_km:.3f}.h5"

    # Cross sections with a quadratic temperature fit, under the RTSOS data
    # directory; used where the gas file has no group for the absorber
    quadratic_t_files = {
        "O3": "O3/Ozone_abs_x_wTemperatureFit.dat",  # Serdyuchenko et al. (2014), fit by P. Zhai
        "NO2": "NO2/crs_NO2_UBremen_cf.dat",  # Bogumil et al. (2003)
    }
    quadratic_t_ref_k = 273.15

    # CH4 is not in the AFGL profiles; RTSOS reads this volume mixing ratio
    ch4_profile_file = "afglus_ch4_vmr.dat"

    @staticmethod
    def axis_weights(
        axis: np.ndarray, values
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Linear interpolation on an ascending axis, clamped to its ends, for
        each of ``values``: the lower and upper node indices and the upper
        node's weight. A one-node axis gives node 0 with weight 0.
        """
        values = np.atleast_1d(np.asarray(values, dtype=float))
        if axis.size == 1:
            node = np.zeros(values.size, dtype=int)
            return node, node, np.zeros(values.size)
        clamped = np.clip(values, axis[0], axis[-1])
        upper = np.clip(np.searchsorted(axis, clamped, side="right"), 1, axis.size - 1)
        lower = upper - 1
        return lower, upper, (clamped - axis[lower]) / (axis[upper] - axis[lower])

    @staticmethod
    def chunked_reads(array, columns: np.ndarray):
        """
        Read ``columns`` (ascending indices along the last axis) of a Zarr
        array one storage chunk at a time. Yields, per chunk, the positions
        in ``columns`` it holds and the block ``array[..., those columns]``.
        """
        chunk_of = columns // array.chunks[-1]
        for chunk in np.unique(chunk_of):
            positions = np.flatnonzero(chunk_of == chunk)
            first, last = int(columns[positions[0]]), int(columns[positions[-1]]) + 1
            block = np.asarray(array[..., first:last])
            yield positions, block[..., columns[positions] - first]

    @staticmethod
    def group_columns(group, wl_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        For a group covering part of the gas file's grid (from its
        ``wl_start``): the positions in ``wl_index`` inside the group, and
        their indices along the group's wavelength axis.
        """
        local = np.asarray(wl_index) - int(group.attrs["wl_start"])
        inside = np.flatnonzero(
            (local >= 0) & (local < group["wavelength_nm"].shape[0])
        )
        return inside, local[inside]

    @classmethod
    def lbl_table_cross_section(
        cls,
        group,
        wl_index: np.ndarray,
        p_pa: np.ndarray,
        t_k: np.ndarray,
        vmr: np.ndarray,
    ) -> np.ndarray:
        """
        Cross section (m2 per molecule) of an ``lbl_table`` group at each
        level on the gas file's wavelengths ``wl_index``, shape (n_level,
        n_wl). Multilinear in ln p, T - t_ref(ln p) and the absorber's mixing
        ratio (linear, not log), each axis clamped to its ends; t_ref linear
        in ln p. Zero outside the group's wavelengths; negative values (from
        rounding at line-window edges) clipped to 0.
        """
        ln_p = np.log(np.asarray(p_pa, dtype=float))
        ln_p_axis = group["ln_p"][...]
        delta_t = np.asarray(t_k, dtype=float) - np.interp(
            ln_p, ln_p_axis, group["t_ref_k"][...]
        )
        nodes = []
        for axis, value in (
            (ln_p_axis, ln_p),
            (group["dT"][...], delta_t),
            (group["vmr"][...], vmr),
        ):
            lower, upper, upper_weight = cls.axis_weights(axis, value)
            nodes.append(((lower, 1.0 - upper_weight), (upper, upper_weight)))

        inside, columns = cls.group_columns(group, wl_index)
        out = np.zeros((ln_p.size, np.size(wl_index)))
        for positions, block in cls.chunked_reads(group["xsec"], columns):
            total = np.zeros((ln_p.size, positions.size))
            for (ip, wp), (it, wt), (iv, wv) in itertools.product(*nodes):
                total += (wp * wt * wv)[:, None] * block[ip, it, iv].astype(float)
            out[:, inside[positions]] = total
        return np.maximum(out, 0.0)

    @classmethod
    def cia_coefficient(
        cls, group, wl_index: np.ndarray, t_k: np.ndarray
    ) -> np.ndarray:
        """
        Collision-induced absorption coefficient (m5 per molecule pair) of a
        ``cia`` group at each level on the gas file's wavelengths
        ``wl_index``, shape (n_level, n_wl): linear in temperature between the
        group's temperatures, clamped to its ends; zero outside the group's
        wavelengths. Negative values (from noisy laboratory datasets in the
        source file) clipped to 0.
        """
        t_k = np.atleast_1d(np.asarray(t_k, dtype=float))
        lower, upper, upper_weight = cls.axis_weights(group["temperature_k"][...], t_k)
        inside, columns = cls.group_columns(group, wl_index)
        out = np.zeros((t_k.size, np.size(wl_index)))
        for positions, block in cls.chunked_reads(group["coefficient"], columns):
            out[:, inside[positions]] = (1.0 - upper_weight)[:, None] * block[
                lower
            ] + upper_weight[:, None] * block[upper]
        return np.maximum(out, 0.0)

    @classmethod
    def mtckd_absorption(
        cls,
        group,
        wl_nm: np.ndarray,
        t_k: np.ndarray,
        n_h2o: np.ndarray,
        n_dry: np.ndarray,
    ) -> np.ndarray:
        """
        Absorption coefficient (m-1) of the MT_CKD water-vapour continuum
        (Mlawer et al. 2012, 2023) at each level, shape (n_level, n_wl), from
        the reference coefficients of an ``mtckd`` group:

            k = n_H2O (sigma_self + sigma_for)
            sigma_self = C_self(nu) (T_ref / T)^texp(nu) (n_H2O / n_ref) R
            sigma_for = C_for(nu) (n_dry / n_ref) R
            R = nu tanh(c2 nu / 2T),  n_ref = p_ref / (k_B T_ref)

        with nu in cm-1 and the coefficients linear in nu, zero outside the
        group's wavenumbers.
        """
        nu = 1e7 / np.asarray(wl_nm, dtype=float)
        grid = group["wavenumber_cm"][...]
        c_self = np.interp(nu, grid, group["self_absco_ref"][...], left=0.0, right=0.0)
        c_foreign = np.interp(
            nu, grid, group["for_absco_ref"][...], left=0.0, right=0.0
        )
        t_exponent = np.interp(nu, grid, group["self_texp"][...])
        t_ref, p_ref, c2 = (
            float(group.attrs[key]) for key in ("ref_temp_k", "ref_press_pa", "c2_cm_k")
        )
        n_ref = p_ref / (cls.boltzmann * t_ref)

        t_k = np.asarray(t_k, dtype=float)[:, None]
        n_h2o = np.asarray(n_h2o, dtype=float)[:, None]
        n_dry = np.asarray(n_dry, dtype=float)[:, None]
        radiation = nu[None] * np.tanh(c2 * nu[None] / (2.0 * t_k))
        sigma = (
            c_self[None] * (t_ref / t_k) ** t_exponent[None] * (n_h2o / n_ref)
            + c_foreign[None] * (n_dry / n_ref)
        ) * radiation
        return n_h2o * sigma

    @staticmethod
    def read_quadratic_t(path: Path) -> np.ndarray:
        """
        Read a quadratic-temperature cross-section file (O3, NO2): rows of
        wavelength (nm), C0, C1, C2 in 1e-20 cm2 (per K, per K2), sorted by
        wavelength, with C0-C2 converted to m2. Header lines (any line that
        is not exactly four numbers) are skipped.
        """
        rows = []
        with open(path, errors="replace") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) != 4:
                    continue
                try:
                    rows.append([float(field) for field in fields])
                except ValueError:
                    continue
        data = np.array(rows)
        data = data[np.argsort(data[:, 0])]

        # 1e-20 cm2 -> m2
        data[:, 1:] *= 1e-24
        return data

    @staticmethod
    def quadratic_t_coefficients(group) -> np.ndarray:
        """A ``quadratic_t`` group as rows of wavelength (nm), C0, C1, C2 (m2)."""
        return np.column_stack(
            [group[name][...] for name in ("wl_nm", "c0", "c1", "c2")]
        )

    @staticmethod
    def quadratic_t_cross_section(
        coeffs: np.ndarray, wl_nm: np.ndarray, t_k: np.ndarray, t0_k: float
    ) -> np.ndarray:
        """
        O3 or NO2 cross section (m2) at each temperature ``t_k`` on ``wl_nm``,
        shape (n_level, n_wl): C0 + C1 dT + C2 dT^2 with dT = T - ``t0_k``,
        coefficients (rows of ``read_quadratic_t``) linear in wavelength.
        Zero outside the coefficients' wavelengths; negative values clipped to 0.
        """
        wl_nm = np.asarray(wl_nm, dtype=float)
        c0, c1, c2 = (
            np.interp(wl_nm, coeffs[:, 0], coeffs[:, col], left=0.0, right=0.0)
            for col in (1, 2, 3)
        )
        delta_t = np.asarray(t_k, dtype=float)[:, None] - t0_k
        sigma = c0[None] + c1[None] * delta_t + c2[None] * delta_t**2
        inside = (wl_nm >= coeffs[0, 0]) & (wl_nm <= coeffs[-1, 0])

        return np.where(inside[None], np.maximum(sigma, 0.0), 0.0)

    @classmethod
    def absorbers(cls, gas_file: GasFile) -> list[str]:
        """Absorption terms included: the gas file's groups, then O3 and NO2
        from RTSOS's files where the gas file has no group for them."""
        return list(gas_file.groups) + [
            gas for gas in cls.quadratic_t_files if gas not in gas_file.groups
        ]

    @classmethod
    def add_dry_air_gases(cls, densities: dict) -> dict:
        """O2 and N2 (m-3) as fixed fractions of dry air, n_air - n_H2O; set in place."""
        dry = densities["air"] - densities["H2O"]
        for gas, fraction in cls.dry_air_fraction.items():
            densities[gas] = fraction * dry
        return densities

    @classmethod
    def gas_number_densities(cls, profile, gas_dir: Path) -> dict:
        """
        Number density (m-3) of air and of each absorber at the profile
        levels: AFGL columns (cm-3) for H2O, CO2, O3 and NO2; CH4 from its
        mixing-ratio file interpolated in z; CO and N2O at constant mixing
        ratio; O2 and N2 as fractions of dry air.
        """
        per_cm3_to_per_m3 = 1e6
        z_ch4, vmr_ch4 = np.loadtxt(
            Path(gas_dir) / "atmmod" / cls.ch4_profile_file,
            comments="#",
            unpack=True,
        )
        order = np.argsort(z_ch4)
        n_air = profile.n_air * per_cm3_to_per_m3

        densities = {
            "air": n_air,
            "H2O": profile.n_h2o * per_cm3_to_per_m3,
            "CO2": profile.n_co2 * per_cm3_to_per_m3,
            "O3": profile.n_o3 * per_cm3_to_per_m3,
            "NO2": profile.n_no2 * per_cm3_to_per_m3,
            "CH4": np.interp(profile.z_km, z_ch4[order], vmr_ch4[order]) * n_air,
            **{gas: vmr * n_air for gas, vmr in cls.constant_vmr.items()},
        }
        return cls.add_dry_air_gases(densities)

    @classmethod
    def level_absorption(
        cls,
        profile,
        densities: dict,
        gas_file: GasFile,
        gas_dir: Path,
        wl_index: np.ndarray,
        by_absorber: bool = False,
    ) -> np.ndarray | dict:
        """
        Gas absorption coefficient (m-1) at every profile level on the gas
        file's wavelengths ``wl_index`` (ascending indices into its grid),
        shape (n_level, n_wl): the sum over the gas file's groups, each
        evaluated by its form, plus O3 and NO2 from RTSOS's files (under
        ``gas_dir``) where the gas file has no group for them. Number
        densities from ``densities`` (``gas_number_densities``). With
        ``by_absorber``, a dict of the parts keyed by group name (O3, NO2 for
        the files).
        """
        wl_index = np.asarray(wl_index)
        wl_nm = gas_file.wl_nm[wl_index]
        p_pa = np.asarray(profile.p_mb, dtype=float) * 100.0
        t_k = np.asarray(profile.t_k, dtype=float)
        n_air = densities["air"]

        parts = {}
        for name, group in gas_file.groups.items():
            form = group.attrs["form"]
            absorber = str(group.attrs["absorber"])
            if form == "lbl_table":
                n_gas = densities[absorber]
                sigma = cls.lbl_table_cross_section(
                    group, wl_index, p_pa, t_k, n_gas / n_air
                )
                parts[name] = sigma * n_gas[:, None]
            elif form == "mtckd":
                n_h2o = densities["H2O"]
                parts[name] = cls.mtckd_absorption(
                    group, wl_nm, t_k, n_h2o, n_air - n_h2o
                )
            elif form == "cia":
                pair = densities[absorber] * densities[str(group.attrs["partner"])]
                parts[name] = cls.cia_coefficient(group, wl_index, t_k) * pair[:, None]
            else:  # quadratic_t
                sigma = cls.quadratic_t_cross_section(
                    cls.quadratic_t_coefficients(group),
                    wl_nm,
                    t_k,
                    float(group.attrs["t0_k"]),
                )
                parts[name] = sigma * densities[absorber][:, None]

        for gas, rel_path in cls.quadratic_t_files.items():
            if gas not in gas_file.groups:
                coeffs = cls.read_quadratic_t(Path(gas_dir) / rel_path)
                sigma = cls.quadratic_t_cross_section(
                    coeffs, wl_nm, t_k, cls.quadratic_t_ref_k
                )
                parts[gas] = sigma * densities[gas][:, None]
        return parts if by_absorber else sum(parts.values())

    @staticmethod
    def column(density: np.ndarray, z_km: np.ndarray) -> float:
        """Vertical column (m-2) of a number density (m-3) at the levels:
        trapezoid in z, the same rule as the layer optical depths."""
        return float(np.trapezoid(density, np.asarray(z_km, dtype=float) * 1e3))

    @classmethod
    def h2o_column_cm(cls, density: np.ndarray, z_km: np.ndarray) -> float:
        """H2O column in g cm-2 (cm of precipitable water) from its number
        density (m-3) at the levels."""
        return cls.column(density, z_km) * cls.m_h2o / cls.avogadro / 1e4

    @classmethod
    def scaled_number_densities(
        cls,
        profile,
        gas_dir: Path,
        h2o_cm: float | None = None,
        co2_ppm: float | None = None,
        ch4_ppm: float | None = None,
    ) -> dict:
        """
        ``gas_number_densities`` with the gases scaled by one factor each
        (the profile shape is kept): H2O so its column above the profile's
        bottom (the surface) is ``h2o_cm`` (g cm-2, as H2OSTR; equal to cm of
        precipitable water); CO2 and CH4 so their column-averaged mixing ratio
        (gas column / air column) is ``co2_ppm`` / ``ch4_ppm``. None leaves a
        gas as in the profile. O2 and N2 follow the scaled H2O (fractions of
        dry air). Columns use ``column`` (the trapezoid rule of the layer
        optical depths), so the integrated column matches exactly.
        """
        densities = cls.gas_number_densities(profile, gas_dir)
        z_km = profile.z_km
        if h2o_cm is not None:
            densities["H2O"] = densities["H2O"] * (
                h2o_cm / cls.h2o_column_cm(densities["H2O"], z_km)
            )
            cls.add_dry_air_gases(densities)
        air_column = cls.column(densities["air"], z_km)
        for gas, ppm in (("CO2", co2_ppm), ("CH4", ch4_ppm)):
            if ppm is not None:
                densities[gas] = densities[gas] * (
                    ppm * 1e-6 * air_column / cls.column(densities[gas], z_km)
                )
        return densities

    @classmethod
    def band_windows(
        cls, wl_nm: np.ndarray, fwhm_nm: np.ndarray, limits_nm: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """
        Wavelength intervals the band averaging needs: each band's centre +-
        ``band_window_fwhm`` FWHM, overlapping ones merged, ascending.

        Raises
        ------
        ValueError
            If a window reaches outside ``limits_nm``, the range covered by
            both the gas file and the RT grid (no extrapolation).
        """
        centre = np.asarray(wl_nm, dtype=float)
        half_width = cls.band_window_fwhm * np.asarray(fwhm_nm, dtype=float)
        lower, upper = centre - half_width, centre + half_width
        low, high = limits_nm
        outside = (lower < low) | (upper > high)
        if outside.any():
            raise ValueError(
                f"{int(outside.sum())} sensor band(s) reach outside {low:g}-{high:g} nm "
                f"(centre +- {cls.band_window_fwhm:g} FWHM), the range covered by both "
                f"the gas file and the RT grid (first: {float(centre[outside][0]):g} nm). "
                "Widen grid.start_nm/end_nm within the gas file, or limit the "
                "wavelength file."
            )
        order = np.argsort(lower)
        merged = []
        for start, stop in zip(lower[order], upper[order]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], stop)
            else:
                merged.append([start, stop])
        return [(float(start), float(stop)) for start, stop in merged]

    @staticmethod
    def fine_wavelength_grid(
        file_wl_nm: np.ndarray, windows: list[tuple[float, float]]
    ) -> np.ndarray:
        """
        The fine grid (nm, ascending) the gas and the coupled terms are
        computed on: the gas file's wavelengths inside the windows.
        """
        inside = np.zeros(file_wl_nm.size, dtype=bool)
        for win_lo, win_hi in windows:
            first = np.searchsorted(file_wl_nm, win_lo, side="left")
            stop = np.searchsorted(file_wl_nm, win_hi, side="right")
            inside[first:stop] = True
        return file_wl_nm[inside]

    @classmethod
    def layer_gas_tau(
        cls,
        layers,
        gas_file: GasFile,
        gas_dir: Path,
        wl_nm: np.ndarray,
        densities: dict,
    ) -> np.ndarray:
        """
        Gas optical depth per RT layer (surface up), shape (n_layer, n_wl):
        level absorption coefficients integrated by the trapezoid rule in z
        (as RTSOS does), ``gas_span_points`` wavelengths at a time to bound
        memory. ``wl_nm`` must lie on the gas file's grid.
        """
        wl_index = gas_file.index(wl_nm)
        dz_m = np.diff(np.asarray(layers.z_km, dtype=float)) * 1e3
        tau = np.zeros((dz_m.size, wl_index.size), dtype=np.float32)
        for start in range(0, wl_index.size, cls.gas_span_points):
            span = slice(start, start + cls.gas_span_points)
            absorption = cls.level_absorption(
                layers, densities, gas_file, gas_dir, wl_index[span]
            )
            tau[:, span] = (
                0.5 * (absorption[:-1] + absorption[1:]) * dz_m[:, None]
            ).astype(np.float32)
        return tau

    @staticmethod
    def check_gas_source(path: Path, source: str) -> None:
        """
        Raise if a gas-stage or sphalb-stage file was made from another gas
        file (its ``gas_source`` attribute differs from ``source``).
        """
        with h5py.File(path, "r") as h5:
            found = h5.attrs.get("gas_source")
        if found != source:
            raise ValueError(
                f"{path} was made from gas file {found!r}, this build uses {source!r}: "
                "delete the sim_path's gas and sphalb folders, or use a fresh sim_path"
            )

    @classmethod
    def write_gas_tau(
        cls,
        result: Path,
        layers,
        gas_file: Path,
        gas_dir: Path,
        wl_nm: np.ndarray,
        h2o_cm: float | None,
        co2_ppm: float | None,
        ch4_ppm: float | None,
        attrs: dict | None = None,
    ) -> Path:
        """
        One gas file: layer optical depths for one (H2O column, surface
        elevation) on the fine grid, with the columns used and the gas file
        it came from (``gas_source``). Skipped if ``result`` exists; written
        to a temporary file and renamed.
        """
        if result.is_file():
            return result
        source = GasFile(gas_file)
        densities = cls.scaled_number_densities(
            layers, gas_dir, h2o_cm, co2_ppm, ch4_ppm
        )
        tau = cls.layer_gas_tau(layers, source, gas_dir, wl_nm, densities)

        z_km = layers.z_km
        air_column = cls.column(densities["air"], z_km)
        result.parent.mkdir(parents=True, exist_ok=True)
        tmp = result.with_name(result.name + ".tmp")
        with h5py.File(tmp, "w") as h5:
            h5.attrs.update(
                {
                    "h2o_cm": cls.h2o_column_cm(densities["H2O"], z_km),
                    "co2_ppm": cls.column(densities["CO2"], z_km) / air_column * 1e6,
                    "ch4_ppm": cls.column(densities["CH4"], z_km) / air_column * 1e6,
                    "gases": ",".join(cls.absorbers(source)),
                    "gas_source": source.source,
                    **(attrs or {}),
                }
            )
            h5["wl_nm"] = np.asarray(wl_nm, dtype=float)
            h5["z_km"] = np.asarray(z_km, dtype=float)
            h5.create_dataset(
                "tau",
                data=tau,
                chunks=(tau.shape[0], min(tau.shape[1], 65536)),
                compression="lzf",
            )
        tmp.replace(result)
        return result

    # ---------------------------------------- applying gas to the RT results

    @staticmethod
    def two_e3(tau: np.ndarray) -> np.ndarray:
        """Transmitted fraction of an isotropic stream through optical depth
        ``tau``: 2 E3(tau), E3 the third exponential integral."""
        return 2.0 * expn(3, tau)

    @staticmethod
    def level_and_mid_depth(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Optical depth from the surface to each level (n_layer + 1, ...) and to
        each layer's middle (n_layer, ...), for layer optical depths ``tau``
        (n_layer, ...) from the surface up.
        """
        to_level = np.vstack([np.zeros(tau.shape[1]), np.cumsum(tau, axis=0)])
        to_mid = 0.5 * (to_level[:-1] + to_level[1:])
        return to_level, to_mid

    @staticmethod
    def band_quadrature(
        fine_wl: np.ndarray, wl_nm: np.ndarray, fwhm_nm: np.ndarray, window_fwhm: float
    ) -> list:
        """
        Per sensor band: (start, stop, weights) with fine-grid indices
        start:stop inside centre +- ``window_fwhm`` FWHM and weights = Gaussian
        response times trapezoid quadrature weights (the fine grid is uneven),
        so that sum(weights * y[start:stop]) approximates the integral of
        response * y. The response is Gaussian with the band's FWHM, as
        ISOFIT's resampling.
        """
        bands = []
        for centre, fwhm in zip(np.asarray(wl_nm, float), np.asarray(fwhm_nm, float)):
            start = int(
                np.searchsorted(fine_wl, centre - window_fwhm * fwhm, side="left")
            )
            stop = int(
                np.searchsorted(fine_wl, centre + window_fwhm * fwhm, side="right")
            )
            band_wl = fine_wl[start:stop]
            if band_wl.size < 2:
                raise ValueError(
                    f"band at {centre:g} nm has fewer than 2 fine-grid points"
                )
            trapezoid = np.zeros(band_wl.size)
            step = np.diff(band_wl)
            trapezoid[:-1] += 0.5 * step
            trapezoid[1:] += 0.5 * step
            sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            response = np.exp(-0.5 * ((band_wl - centre) / sigma) ** 2)
            bands.append((start, stop, response * trapezoid))
        return bands

    @staticmethod
    def to_fine(
        ln_wl_rt: np.ndarray,
        values: np.ndarray,
        ln_wl_fine: np.ndarray,
        log: bool = True,
    ) -> np.ndarray:
        """
        A smooth RT-grid quantity (last axis over the RT wavelengths) on the
        fine grid, in ln(wavelength): shape-preserving cubic (PCHIP) in
        ln(values) if ``log`` and values > 0 everywhere, otherwise linear.

        Raises
        ------
        ValueError
            If a fine-grid wavelength lies outside the RT grid (no
            extrapolation).
        """
        ln_wl_fine = np.asarray(ln_wl_fine, dtype=float)
        if ln_wl_fine.size and (
            ln_wl_fine.min() < ln_wl_rt[0] or ln_wl_fine.max() > ln_wl_rt[-1]
        ):
            raise ValueError(
                f"fine-grid wavelengths {np.exp(ln_wl_fine.min()):g}-{np.exp(ln_wl_fine.max()):g} nm "
                f"reach outside the RT grid {np.exp(ln_wl_rt[0]):g}-{np.exp(ln_wl_rt[-1]):g} nm"
            )
        values = np.asarray(values, dtype=float)
        if log and np.all(values > 0):
            return np.exp(
                PchipInterpolator(ln_wl_rt, np.log(values), axis=-1)(ln_wl_fine)
            )
        rows = values.reshape(-1, values.shape[-1])
        fine = np.array([np.interp(ln_wl_fine, ln_wl_rt, row) for row in rows])
        return fine.reshape(values.shape[:-1] + (ln_wl_fine.size,))

    @classmethod
    def path_weights(
        cls,
        tau_r: np.ndarray,
        tau_a: np.ndarray,
        ssa_a: np.ndarray,
        phase_r: np.ndarray,
        phase_a: np.ndarray,
        mu_s: float,
        mu_v: float,
        det_level: int,
    ) -> np.ndarray | None:
        """
        Single-scattering share of each layer in the path signal, shape
        (n_layer, n_rt), layers surface up, summing to 1 over the layers below
        the detector (``det_level`` = the detector's level index; n_layer at
        TOA):

            w_l ~ (tau_R,l P_R + ssa_a tau_a,l P_a) exp(-tau(TOA->l)/mu_s - tau(l->det)/mu_v)

        tau_r, tau_a (n_layer, n_rt) gas-free; ssa_a, phase_r, phase_a (n_rt,)
        with phase_* the phase-matrix element at the point's scattering angle
        (P11 for I, |P12| for Q and U). Optical depths to the layer middle.
        Where the element vanishes everywhere (|P12| at exact backscatter),
        returns None.
        """
        to_level, to_mid = cls.level_and_mid_depth(tau_r + tau_a)
        above = to_level[-1] - to_mid
        to_detector = to_level[det_level] - to_mid
        source = tau_r * phase_r[None] + ssa_a[None] * tau_a * phase_a[None]
        weights = source * np.exp(-above / mu_s - to_detector / mu_v)
        weights[det_level:] = 0.0
        total = weights.sum(axis=0)
        if np.any(total <= 0):
            return None
        return weights / total

    @classmethod
    def path_gas_factor(
        cls,
        w_fine: np.ndarray,
        tau_g: np.ndarray,
        mu_s: float,
        mu_v: float,
        det_level: int,
    ) -> np.ndarray:
        """
        Gas factor of the path signal on the fine grid:
        sum_l w_l exp(-tau_g(TOA->l)/mu_s - tau_g(l->det)/mu_v), layers below
        the detector; w_fine and tau_g (n_layer, n_fine), surface up.
        """
        to_level, to_mid = cls.level_and_mid_depth(tau_g)
        below = slice(0, det_level)
        transmittance = np.exp(
            -(to_level[-1] - to_mid[below]) / mu_s
            - (to_level[det_level] - to_mid[below]) / mu_v
        )
        return np.sum(w_fine[below] * transmittance, axis=0)

    @classmethod
    def sphalb_weights(
        cls, tau_r: np.ndarray, tau_a: np.ndarray, ssa_a: np.ndarray
    ) -> np.ndarray:
        """
        Share of each layer in the spherical albedo, shape (n_layer, n_rt):
        w_l ~ tau_s,l [2 E3(tau(0->l))]^2, tau_s the layer's scattering
        optical depth, optical depth to the layer middle.
        """
        _, to_mid = cls.level_and_mid_depth(tau_r + tau_a)
        weights = (tau_r + ssa_a[None] * tau_a) * cls.two_e3(to_mid) ** 2
        return weights / weights.sum(axis=0)

    @classmethod
    def sphalb_gas_factor(cls, w_fine: np.ndarray, tau_g: np.ndarray) -> np.ndarray:
        """sum_l w_l [2 E3(tau_g(0->l))]^2 on the fine grid: the gas factor
        of the spherical albedo."""
        _, to_mid = cls.level_and_mid_depth(tau_g)
        return np.sum(w_fine * cls.two_e3(to_mid) ** 2, axis=0)


class SoSRunner:
    """
    Mixin: input files for and output of ``rtsos_rao_dg`` (one monochromatic
    run). No ``__init__``; constants are class attributes.

    Each (run key, wavelength) has two runs: R0 (``r0``) with a black surface,
    at every solar zenith, giving the path radiance and the downward
    irradiance; and R-alpha (``ra``) with a Lambertian surface of albedo
    alpha, at one solar zenith, giving the upward transmittance and the
    spherical albedo.
    """

    # rtsos_rao_dg reads its angles from this name in the working directory
    sosi_angle_file = "sosi.amu"
    # Layer/surface/numerics input and output, passed on the command line
    sosi_input_file = "sosi.dat"
    sos_output_file = "sos.out"

    # RTSOS reads file names into CHARACTER(LEN=180)
    max_path_length = 180

    # Detector altitudes closer than this to a profile level reuse that level
    level_tol_km = 1e-6

    #: Column order of RTSOS phase matrices (.pmtx files and Mie tables)
    phase_matrix_elements = ("P11", "P22", "P33", "P44", "P12", "P34")

    # Most scattering angles rtsos_rao_dg reads from one .pmtx file (NUMMIEANGMAX)
    max_pmtx_angles = 4200

    # A phase function averaging further than this from 1 is wrong input, not
    # quadrature error (the coarse-mode forward peak gives <= 0.2%)
    pmtx_norm_tol = 0.01

    @classmethod
    def write_sosi_amu(
        cls,
        folder: Path,
        solar_zenith_deg: np.ndarray,
        view_zenith_deg: np.ndarray,
        azimuth_deg: np.ndarray,
    ) -> Path:
        """
        ``sosi.amu`` for one run: incident directions 180 - solar zenith, then
        the upward view zeniths and the azimuths, one value per line.

        Azimuths are in the RTSOS convention (0 = glint side, counterclockwise);
        converting from the LUT's relative azimuth is the caller's job.

        Raises
        ------
        ValueError
            If a solar or view zenith is outside [0, 90) deg, an azimuth outside
            [0, 360] deg, or a list is empty.
        """
        sza = np.atleast_1d(np.asarray(solar_zenith_deg, dtype=float))
        vza = np.atleast_1d(np.asarray(view_zenith_deg, dtype=float))
        phi = np.atleast_1d(np.asarray(azimuth_deg, dtype=float))

        for name, angles in (("solar zenith", sza), ("view zenith", vza)):
            if not angles.size or np.any((angles < 0) | (angles >= 90)):
                raise ValueError(
                    f"{name} angles must lie in [0, 90) deg, got {angles.tolist()}"
                )
        if not phi.size or np.any((phi < 0) | (phi > 360)):
            raise ValueError(f"azimuths must lie in [0, 360] deg, got {phi.tolist()}")

        lines = [f"{sza.size}"]
        lines += [f"{180.0 - angle:.6f}" for angle in sza]
        lines += [f"{vza.size} {phi.size}"]
        lines += [f"{angle:.6f}" for angle in vza]
        lines += [f"{angle:.6f}" for angle in phi]
        path = folder / cls.sosi_angle_file
        path.write_text("\n".join(lines) + "\n")

        return path

    @classmethod
    def write_sosi_dat(
        cls,
        folder: Path,
        optics: LayerOptics,
        layers: AtmosphereProfile,
        wl_nm: float,
        detector_km: list[float] | None,
        albedo: float,
        numerics,
        pmtx_files: list[Path],
    ) -> np.ndarray:
        """
        ``sosi.dat`` for one run, records from the top down: a detector at TOA,
        the layers (with detectors at the given boundaries), a detector at the
        surface, then the Lambertian surface, the numerics and the phase-matrix
        files.

        Every record has exactly 7 numbers: layers ``IPT tau ssa wl_um T 0 h``
        (layer l, counted from the surface, uses IPT = l; T is the mean of its
        boundaries; h is its top above the surface in km, used by RTSOS only in
        pseudo-spherical mode); detectors ``-1000 0 0 0 0 0 0``; surface
        ``-200 albedo 1 1.5 0 0 0``. RTSOS places detectors by their position
        in the list. Phase-matrix files are written relative to ``folder`` and
        quoted (list-directed input would stop an unquoted name at ``/``).

        Parameters
        ----------
        optics : LayerOptics
            Layers from the surface up, as ``layers``.
        detector_km : list[float] or None
            Detector altitudes besides TOA and surface (km, same reference as
            ``layers.z_km``); each must be a layer boundary.
        numerics
            Object with ``ncol, nquad_a, nquad_o, maxlord, maxmord``.
        pmtx_files : list[Path]
            One file per layer, surface up (``write_layer_pmtx``).

        Returns
        -------
        np.ndarray
            Detector altitudes (km) in output order: TOA first, surface last.

        Raises
        ------
        ValueError
            On inconsistent sizes, non-physical optics or albedo, a detector
            that is not a layer boundary, or a file name RTSOS cannot read.
        """
        z_km = np.asarray(layers.z_km, dtype=float)
        n_layer = z_km.size - 1
        tau = np.asarray(optics.tau, dtype=float)
        ssa = np.asarray(optics.ssa, dtype=float)
        if tau.shape != (n_layer,) or ssa.shape != (n_layer,):
            raise ValueError(f"optics have {tau.size} layers, profile has {n_layer}")
        if len(pmtx_files) != n_layer:
            raise ValueError(
                f"{len(pmtx_files)} phase-matrix files for {n_layer} layers"
            )
        if not (np.all(np.isfinite(tau)) and np.all(tau > 0)):
            raise ValueError("layer optical depths must be finite and > 0")
        if np.any(ssa < 0) or np.any(ssa > 1 + 1e-12):
            raise ValueError("single-scattering albedos must lie in [0, 1]")
        ssa = np.clip(ssa, 0.0, 1.0)
        if not 0 <= albedo <= 1:
            raise ValueError(f"surface albedo must lie in [0, 1], got {albedo}")

        # Detector levels (index into z_km): surface, requested, TOA
        detector_levels = {0, n_layer}
        for alt in detector_km or []:
            hit = np.flatnonzero(np.isclose(z_km, alt, rtol=0.0, atol=cls.level_tol_km))
            if hit.size != 1:
                raise ValueError(f"detector at {alt} km is not a layer boundary")
            detector_levels.add(int(hit[0]))

        names = []
        for pmtx_file in pmtx_files:
            name = os.path.relpath(pmtx_file, folder)
            if len(name) > cls.max_path_length or "'" in name:
                raise ValueError(
                    f"phase-matrix file name {name!r} is longer than "
                    f"{cls.max_path_length} characters or contains a quote"
                )
            names.append(f"'{name}'")

        detector = "-1000 0 0 0 0 0 0"
        wl_um = units.nm_to_micron(float(wl_nm))
        records = []
        for level in range(n_layer, -1, -1):
            if level in detector_levels:
                records.append(detector)
            if level > 0:
                layer = level - 1  # layer between levels level-1 and level
                t_mean = 0.5 * (layers.t_k[layer] + layers.t_k[layer + 1])
                records.append(
                    f"{level} {tau[layer]:.10e} {ssa[layer]:.12f} {wl_um:.6f} "
                    f"{t_mean:.3f} 0 {z_km[layer + 1] - z_km[0]:.6f}"
                )
        records.append(f"-200 {albedo:.10f} 1.0 1.5 0 0 0")
        records.append(f"{numerics.ncol} {numerics.nquad_a} {numerics.nquad_o}")
        records.append(f"{n_layer} {numerics.maxlord} {numerics.maxmord}")
        records += names

        (folder / cls.sosi_input_file).write_text("\n".join(records) + "\n")
        return z_km[sorted(detector_levels, reverse=True)]

    @staticmethod
    def read_sos_output(
        path: Path,
        n_sun: int,
        view_zenith_deg: np.ndarray,
        azimuth_deg: np.ndarray,
    ) -> SoSOutput:
        """
        Parse an ``rtsos_rao_dg`` output file. Per detector and sun angle it
        holds the solar mu (negative: downward), the downward and upward
        irradiance, and rows ``THETA PHI I Q U V`` with azimuth outer and view
        zenith inner. The printed angles (2 decimals) are checked against the
        requested ones.

        Raises
        ------
        ValueError
            If the file does not match the requested angles or holds
            non-finite values.
        """
        vza = np.atleast_1d(np.asarray(view_zenith_deg, dtype=float))
        phi = np.atleast_1d(np.asarray(azimuth_deg, dtype=float))
        n_row = vza.size * phi.size
        number = r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?|[-+]?(?:nan|inf)"

        mu0, e_down, e_up, blocks = [], [], [], []
        lines = Path(path).read_text().splitlines()
        line_no = 0
        while line_no < len(lines):
            line = lines[line_no].strip()
            if line.startswith("SOLAR MU0="):
                mu0.append(float(line.split("=")[1]))
                e_down.append(float(lines[line_no + 1].split("=")[1]))
                e_up.append(float(lines[line_no + 2].split("=")[1]))
                block = []
                for row in lines[line_no + 4 : line_no + 4 + n_row]:
                    block.append(
                        [float(value) for value in re.findall(number, row, re.I)]
                    )
                blocks.append(np.array(block))
                line_no += 4 + n_row
            else:
                line_no += 1

        n_block = len(mu0)
        if n_block == 0 or n_block % n_sun:
            raise ValueError(
                f"{path}: {n_block} sun-angle blocks, expected a multiple of {n_sun}"
            )
        if any(block.shape != (n_row, 6) for block in blocks):
            raise ValueError(f"{path}: expected {n_row} rows of 6 values per block")

        n_det = n_block // n_sun
        data = np.array(blocks).reshape(n_det, n_sun, phi.size, vza.size, 6)

        # Azimuth outer, view zenith inner; angles printed with 2 decimals
        if not (
            np.allclose(data[..., 0], vza[None, None, None, :], atol=0.006)
            and np.allclose(data[..., 1], phi[None, None, :, None], atol=0.006)
        ):
            raise ValueError(f"{path}: output angles differ from the requested ones")

        out = SoSOutput(
            mu0=-np.array(mu0).reshape(n_det, n_sun)[0],
            e_down=np.array(e_down).reshape(n_det, n_sun),
            e_up=np.array(e_up).reshape(n_det, n_sun),
            stokes=data[..., 2:].transpose(0, 1, 3, 2, 4),
        )
        if not all(
            np.all(np.isfinite(arr)) for arr in (out.e_down, out.e_up, out.stokes)
        ):
            raise ValueError(f"{path}: non-finite values in the RTSOS output")

        return out

    # A run whose checks exceed this is logged as inconsistent (relative
    # azimuth spread of the upward transmittance, |U|/I of the surface term,
    # negative diffuse terms, S outside [0, 1])
    run_check_tol = 1e-3

    @classmethod
    def run_monochromatic_rt(
        cls,
        exe: Path,
        folder: Path,
        result: Path,
        optics: LayerOptics,
        layers: AtmosphereProfile,
        angle_deg: np.ndarray,
        wl_nm: float,
        detector_km: list[float] | None,
        solar_zenith_deg: np.ndarray,
        view_zenith_deg: np.ndarray,
        azimuth_deg: np.ndarray,
        albedo: float,
        numerics,
        keep_raw: bool,
        attrs: dict | None = None,
        write_only: bool = False,
    ) -> Path:
        """
        The two ``rtsos_rao_dg`` runs of one (run key, wavelength), parsed into
        one HDF5 file ``result``: R0 with a black surface at every solar
        zenith, and R-alpha with a Lambertian surface of ``albedo`` at the
        first solar zenith. Both share one set of phase-matrix files (.pmtx)
        and cover every view zenith, azimuth and detector in one run.
        Skipped if ``result`` exists.

        Azimuths are in the RTSOS convention. ``write_only`` (ISOFIT's
        configure_and_exit) writes the inputs and stops before running RTSOS.
        Raw files are deleted after parsing unless ``keep_raw``.

        Returns
        -------
        Path
            ``result``
        """
        if result.is_file():
            return result

        sza = np.atleast_1d(np.asarray(solar_zenith_deg, dtype=float))
        pmtx = cls.write_layer_pmtx(folder / "pmtx", angle_deg, optics)

        outputs = {}
        for name, run_albedo, run_sza in (("r0", 0.0, sza), ("ra", albedo, sza[:1])):
            run_dir = folder / name
            run_dir.mkdir(parents=True, exist_ok=True)

            detector_alt = cls.write_sosi_dat(
                run_dir, optics, layers, wl_nm, detector_km, run_albedo, numerics, pmtx
            )
            cls.write_sosi_amu(run_dir, run_sza, view_zenith_deg, azimuth_deg)

            if write_only:
                continue

            run_executable(exe, [cls.sosi_input_file, cls.sos_output_file], run_dir)
            outputs[name] = cls.read_sos_output(
                run_dir / cls.sos_output_file,
                run_sza.size,
                view_zenith_deg,
                azimuth_deg,
            )
        if write_only:
            return result

        # Optical depth from the surface to each level, and at each detector
        z_km = np.asarray(layers.z_km, dtype=float)
        tau_to_level = np.concatenate([[0.0], np.cumsum(optics.tau)])
        detector_levels = [int(np.argmin(np.abs(z_km - alt))) for alt in detector_alt]

        # May want to remove these checks
        # checks = cls.check_run(
        #     outputs["r0"], outputs["ra"], albedo, tau_to_level[-1],
        #     tau_to_level[detector_levels], view_zenith_deg
        # )
        # for msg in checks:
        #     Logger.warning(f"{result}: {msg}")

        cls.write_run_file(
            result,
            attrs={
                "wl_nm": wl_nm,
                "albedo": albedo,
                "ra_sun_index": 0,
                **(attrs or {}),
            },
            axes={
                "solar_zenith_deg": sza,
                "view_zenith_deg": view_zenith_deg,
                "azimuth_deg": azimuth_deg,
                "detector_km": detector_alt,
            },
            layer_tau=optics.tau,
            tau_below_detector=tau_to_level[detector_levels],
            outputs=outputs,
        )

        if not keep_raw:
            shutil.rmtree(folder, ignore_errors=True)
        return result

    # Columns of the radiance table in a run file
    run_file_columns = (
        "run",
        "detector_km",
        "solar_zenith_deg",
        "view_zenith_deg",
        "azimuth_deg",
        "I",
        "Q",
        "U",
        "V",
    )
    # Runs in a run file, in table order (0 = R0, black; 1 = R-alpha, Lambertian)
    run_names = ("r0", "ra")

    @classmethod
    def write_run_file(
        cls,
        path: Path,
        attrs: dict,
        axes: dict,
        layer_tau: np.ndarray,
        tau_below_detector: np.ndarray,
        outputs: dict,
    ) -> Path:
        """
        One (run key, wavelength) result as text: a commented JSON header with
        ``attrs`` (wl_nm, albedo, ra_sun_index, ...), the angle and detector
        ``axes``, the layer optical depths, and per run (R0, R-alpha) mu0 and
        the downward and upward irradiance per detector and sun angle; then one
        table row per run, detector, sun angle, view zenith and azimuth (that
        loop order) with the angles and I, Q, U, V. Azimuths are RTSOS's.

        The header holds full precision (JSON); the radiances keep 10
        significant digits, more than RTSOS prints, so nothing is lost.
        Written to a temporary file and renamed.
        """

        def as_list(values):
            return np.asarray(values, dtype=float).tolist()

        header = {
            "attrs": {
                key: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                for key, v in attrs.items()
            },
            **{key: as_list(values) for key, values in axes.items()},
            "layer_tau": as_list(layer_tau),
            "tau_below_detector": as_list(tau_below_detector),
        }
        sza = np.asarray(axes["solar_zenith_deg"], dtype=float)
        rows = []
        for run_index, name in enumerate(cls.run_names):
            output = outputs[name]
            header[name] = {
                key: as_list(getattr(output, key)) for key in ("mu0", "e_down", "e_up")
            }
            run_sza = sza if name == "r0" else sza[[attrs["ra_sun_index"]]]
            grids = np.meshgrid(
                axes["detector_km"],
                run_sza,
                axes["view_zenith_deg"],
                axes["azimuth_deg"],
                indexing="ij",
            )
            angles = np.stack([g.ravel() for g in grids], axis=-1)
            stokes = np.asarray(output.stokes, dtype=float).reshape(-1, 4)
            rows.append(
                np.column_stack([np.full(len(angles), run_index), angles, stokes])
            )

        lines = [
            "RTSOS run result: parsed rtsos_rao_dg output for one (run key, wavelength)"
        ]
        # One header entry per line (each JSON value on one line)
        entries = [
            f" {json.dumps(key)}: {json.dumps(value)}" for key, value in header.items()
        ]
        lines += [
            "--- header (JSON) ---",
            "{",
            *",\n".join(entries).splitlines(),
            "}",
            "--- end header ---",
        ]
        lines += [" ".join(cls.run_file_columns)]

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        np.savetxt(
            tmp,
            np.vstack(rows),
            fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.9e", "%.9e", "%.9e", "%.9e"],
            header="\n".join(lines),
        )
        tmp.replace(path)
        return path

    @classmethod
    def read_run_file(cls, path: Path) -> dict:
        """
        One run file (``write_run_file``): the header entries, with each run's
        ``stokes`` (detector, sun, view, azimuth, IQUV) added from the table.

        Raises
        ------
        ValueError
            If the table does not match the header's axes.
        """
        header_lines, in_header = [], False
        with open(path) as handle:
            for line in handle:
                if not line.startswith("#"):
                    break
                text = line[2:].rstrip("\n")
                if text == "--- header (JSON) ---":
                    in_header = True
                elif text == "--- end header ---":
                    in_header = False
                elif in_header:
                    header_lines.append(text)
        header = json.loads("\n".join(header_lines))
        table = np.loadtxt(path, comments="#", ndmin=2)

        sza = np.asarray(header["solar_zenith_deg"])
        vza = np.asarray(header["view_zenith_deg"])
        phi = np.asarray(header["azimuth_deg"])
        det = np.asarray(header["detector_km"])
        for run_index, name in enumerate(cls.run_names):
            run_sza = sza if name == "r0" else sza[[header["attrs"]["ra_sun_index"]]]
            shape = (det.size, run_sza.size, vza.size, phi.size)
            rows = table[table[:, 0] == run_index]
            if rows.shape[0] != np.prod(shape):
                raise ValueError(
                    f"{path}: {rows.shape[0]} rows for run {name}, expected {np.prod(shape)}"
                )
            rows = rows.reshape(*shape, len(cls.run_file_columns))
            expected = np.meshgrid(det, run_sza, vza, phi, indexing="ij")
            if not all(
                np.allclose(rows[..., 1 + i], grid, atol=1e-5)
                for i, grid in enumerate(expected)
            ):
                raise ValueError(
                    f"{path}: table angles differ from the header for run {name}"
                )
            header[name]["stokes"] = rows[..., 5:]
            for key in ("mu0", "e_down", "e_up"):
                header[name][key] = np.asarray(header[name][key])
        return header

    @classmethod
    def check_run(
        cls,
        r0: SoSOutput,
        ra: SoSOutput,
        albedo: float,
        tau_column: float,
        tau_below_detector: np.ndarray,
        view_zenith_deg: np.ndarray,
    ) -> list[str]:
        """
        Consistency of one R0/R-alpha pair, before any guard: spherical
        albedo in [0, 1], upward transmittance independent of azimuth, surface
        term unpolarized in U, transmittances <= 1, diffuse terms >= 0.
        Returns messages for the checks that exceed ``run_check_tol``.
        """
        tol = cls.run_check_tol
        msgs = []
        mu_s = r0.mu0
        e_surface_black = r0.e_down[-1]
        e_surface_lambertian = ra.e_down[-1, 0]
        if e_surface_lambertian <= np.finfo(float).eps:
            return msgs  # no light at the surface: readSim's guards apply

        sphalb = (1.0 - e_surface_black[0] / e_surface_lambertian) / albedo
        if not -tol <= sphalb <= 1.0 + tol:
            msgs.append(f"spherical albedo {sphalb:.4g} outside [0, 1]")

        # Surface-leaving radiance at the sensor per unit surface radiance
        surface = (ra.stokes[:, 0] - r0.stokes[:, 0]) / (
            albedo * e_surface_lambertian / np.pi
        )
        surface_i = surface[..., 0]  # (detector, view, azimuth)
        mean = surface_i.mean(axis=-1)
        lit = mean > tol
        if lit.any():
            spread = (
                (surface_i.max(axis=-1) - surface_i.min(axis=-1))[lit] / mean[lit]
            ).max()
            if spread > tol:
                msgs.append(f"upward transmittance varies by {spread:.2g} over azimuth")
            max_u_ratio = (np.abs(surface[..., 2]).max(axis=-1)[lit] / mean[lit]).max()
            if max_u_ratio > tol:
                msgs.append(f"surface term has |U|/I up to {max_u_ratio:.2g}")

        t_down = e_surface_black / (np.pi * mu_s)
        if np.any(t_down > 1.0 + tol):
            msgs.append(f"downward transmittance up to {t_down.max():.4g} > 1")
        down_dif = t_down - np.exp(-tau_column / mu_s)
        if down_dif.min() < -tol:
            msgs.append(f"diffuse downward transmittance down to {down_dif.min():.3g}")

        mu_v = np.cos(np.radians(np.asarray(view_zenith_deg, dtype=float)))
        up_dif = mean - np.exp(-np.asarray(tau_below_detector)[:, None] / mu_v[None, :])
        if lit.any() and up_dif[lit].min() < -tol:
            msgs.append(f"diffuse upward transmittance down to {up_dif[lit].min():.3g}")
        return msgs

    @classmethod
    def read_run(cls, folder: Path, n_wl: int) -> dict:
        """
        One run key's results (written by ``run_monochromatic_rt``): the ``wl*.txt`` files in
        ``folder`` stacked over wavelength into the arrays readSim uses
        (shapes: w wavelengths, d detectors, s sun angles, v views, a azimuths).

        Raises
        ------
        FileNotFoundError
            If ``folder`` does not hold exactly ``n_wl`` wavelength files.
        ValueError
            If the files disagree in geometry or R-alpha settings.
        """
        files = sorted(folder.glob("wl*.txt"))
        if len(files) != n_wl:
            raise FileNotFoundError(
                f"{folder}: {len(files)} of {n_wl} wavelength files"
            )

        parts = []
        for path in files:
            run = cls.read_run_file(path)
            parts.append(
                {
                    "wl_nm": float(run["attrs"]["wl_nm"]),
                    "albedo": float(run["attrs"]["albedo"]),
                    "ra_sun_index": int(run["attrs"]["ra_sun_index"]),
                    "geometry": [
                        np.asarray(run[key])
                        for key in (
                            "solar_zenith_deg",
                            "view_zenith_deg",
                            "azimuth_deg",
                            "detector_km",
                        )
                    ],
                    "mu0": run["r0"]["mu0"],
                    "r0_stokes": run["r0"]["stokes"],
                    "r0_e_down": run["r0"]["e_down"],
                    "ra_stokes": run["ra"]["stokes"],
                    "ra_e_down": run["ra"]["e_down"],
                    "tau_column": float(np.sum(run["layer_tau"])),
                    "tau_below_detector": np.asarray(run["tau_below_detector"]),
                }
            )
        parts.sort(key=lambda part: part["wl_nm"])

        first = parts[0]
        for part in parts[1:]:
            same_geometry = all(
                np.array_equal(axis, first_axis)
                for axis, first_axis in zip(part["geometry"], first["geometry"])
            )
            same_albedo_run = (
                part["albedo"] == first["albedo"]
                and part["ra_sun_index"] == first["ra_sun_index"]
            )
            if not (same_geometry and same_albedo_run):
                raise ValueError(
                    f"{folder}: wavelength files differ in geometry or R-alpha"
                )

        def stack(key):
            return np.stack([part[key] for part in parts])

        sza, vza, phi, detector_alt = first["geometry"]
        return {
            "wl_nm": stack("wl_nm"),
            "mu0": first["mu0"],
            "solar_zenith_deg": sza,
            "view_zenith_deg": vza,
            "azimuth_deg": phi,
            "detector_km": detector_alt,
            "ra_sun_index": first["ra_sun_index"],
            "albedo": first["albedo"],
            "r0_stokes": stack("r0_stokes"),
            "r0_e_down": stack("r0_e_down"),
            "ra_stokes": stack("ra_stokes"),
            "ra_e_down": stack("ra_e_down"),
            "tau_column": stack("tau_column"),
            "tau_below_detector": stack("tau_below_detector"),
        }

    @staticmethod
    def phase_function_mean(angle_deg: np.ndarray, p11: np.ndarray) -> np.ndarray:
        """
        1/2 of the integral of P11 over cos(angle), with P11 taken as linear in
        angle between grid points and each segment integrated exactly. Over the
        last axis of ``p11``; 1 for a normalized phase function.
        """
        theta = np.radians(np.asarray(angle_deg, dtype=float))
        p11 = np.asarray(p11, dtype=float)
        theta_a, theta_b = theta[:-1], theta[1:]
        p11_a, p11_b = p11[..., :-1], p11[..., 1:]
        width = theta_b - theta_a
        # integral of sin(theta) and of (theta - theta_a) sin(theta) over [theta_a, theta_b]
        int_sin = np.cos(theta_a) - np.cos(theta_b)
        int_ramp_sin = np.sin(theta_b) - np.sin(theta_a) - width * np.cos(theta_b)
        return 0.5 * np.sum(
            p11_a * int_sin + (p11_b - p11_a) / width * int_ramp_sin, axis=-1
        )

    @classmethod
    def write_pmtx(cls, path: Path, angle_deg: np.ndarray, phmx: np.ndarray) -> None:
        """
        One rtsos_rao_dg phase-matrix file: a header line starting with the
        token ``<``, then rows of scattering angle (deg) and the six elements in
        ``phase_matrix_elements`` order. RTSOS reads rows until the angle is
        180 deg.

        All elements are divided by the mean of P11 (``phase_function_mean``),
        so P11 is normalized on the written grid. RTSOS renormalizes only means
        within 0.1% of 1 and switches to its delta-fit truncation otherwise;
        normalizing here keeps the same truncation for every layer and wavelength.

        Raises
        ------
        ValueError
            If the angles do not increase from 0 to 180 deg, there are too many,
            the matrix has the wrong shape or non-finite values, or P11 is far
            from normalized.
        """
        angle = np.asarray(angle_deg, dtype=float)
        phmx = np.asarray(phmx, dtype=float)
        if phmx.shape != (angle.size, 6):
            raise ValueError(
                f"phase matrix has shape {phmx.shape}, expected ({angle.size}, 6)"
            )
        if not np.all(np.isfinite(phmx)):
            raise ValueError(f"phase matrix has non-finite values ({path})")
        if angle.size > cls.max_pmtx_angles:
            raise ValueError(
                f"{angle.size} scattering angles; rtsos_rao_dg reads at most "
                f"{cls.max_pmtx_angles}"
            )
        if (
            angle[0] != 0.0
            or abs(angle[-1] - 180.0) > 1e-6
            or np.any(np.diff(angle) <= 0)
        ):
            raise ValueError(
                "scattering angles must increase strictly from 0 to 180 deg"
            )

        norm = cls.phase_function_mean(angle, phmx[:, 0])
        if abs(norm - 1.0) > cls.pmtx_norm_tol:
            raise ValueError(f"phase function averages to {norm:.6f}, not 1 ({path})")

        rows = np.column_stack([angle, phmx / norm])
        rows[-1, 0] = 180.0  # RTSOS stops at 180 within 1e-4
        header = "<  " + "  ".join(
            "F" + element[1:] for element in cls.phase_matrix_elements
        )
        np.savetxt(path, rows, fmt="%.8e", header=header, comments="")

    @classmethod
    def write_layer_pmtx(
        cls, folder: Path, angle_deg: np.ndarray, optics: LayerOptics
    ) -> list[Path]:
        """
        One .pmtx file per layer (``layer01.pmtx`` ... surface up) in ``folder``.
        Shared by the R0 and R-alpha runs of one (run key, wavelength).

        Returns
        -------
        list[Path]
            The files, in layer order (layer l is selected by IPT = l).
        """
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for i, layer in enumerate(optics.phmx, start=1):
            path = folder / f"layer{i:02d}.pmtx"
            cls.write_pmtx(path, angle_deg, layer)
            files.append(path)
        return files


class RtsosRT(
    BaseAtmosphere,
    RayleighOpticalProperties,
    AerosolOpticalProperties,
    GasOpticalProperties,
    SoSRunner,
    Writer,
):
    """
    Radiative Transfer model based on Successive Orders of Scattering

    For all conventions for code development please refer to: https://github.com/aoog-umbc/rtsos
    (CC BY-NC 4.0; installed separately)

    References
    --------
    Zhai, P., Hu, Y., Trepte, C. R., & Lucker, P. L. (2009). A vector radiative transfer model for coupled atmosphere and ocean systems based on successive order of scattering method. Optics Express, 17(4), 2057. https://doi.org/10.1364/oe.17.002057

    Zhai, P., Hu, Y., Winker, D. M., Franz, B. A., Werdell, J., & Boss, E. (2017). Vector radiative transfer model for coupled atmosphere and ocean systems including inelastic sources in ocean waters. Optics Express, 25(8), A223. https://doi.org/10.1364/oe.25.00a223

    Zhai, P., Gao, M., Franz, B. A., Werdell, P. J., Ibrahim, A., Hu, Y., & Chowdhary, J. (2022). A Radiative Transfer Simulator for PACE: Theory and Applications. Frontiers in Remote Sensing, 3. https://doi.org/10.3389/frsen.2022.840188
    """

    # Atmosphere profile read from <rtsos gas tables>/atmmod/
    profile_files = {
        "ATM_TROPICAL": "afglt.dat",
        "ATM_MIDLAT_SUMMER": "afglms.dat",
        "ATM_MIDLAT_WINTER": "afglmw.dat",
        "ATM_SUBARC_SUMMER": "afglss.dat",
        "ATM_SUBARC_WINTER": "afglsw.dat",
        "ATM_US_STANDARD_1976": "afglus.dat",
    }

    lut_keys = RtsosKeys

    # LUT dimension holding the aerosol optical depth at 550 nm (on the LUT
    # grid, else from the template)
    aot_key = "AOT550"

    # LUT dimensions holding the fine and coarse optical depths at 550 nm
    # instead (both on the LUT grid)
    mode_aot_keys = ("AOT550_FINE", "AOT550_COARSE")

    # Aerosol models whose Mie tables split cleanly into fine and coarse modes
    mode_split_models = (-1,)

    # Run name per (aerosol, surface elevation), with AOT550 or with the
    # fine and coarse optical depths (no per-sim gas)
    point_run_name = "aot{aot550:.4f}_elev{surface_elevation_km:.3f}"
    mode_run_name = (
        "aotf{aot_fine:.4f}_aotc{aot_coarse:.4f}_elev{surface_elevation_km:.3f}"
    )

    # Geometry the RT needs: LUT dimension -> key in template_defaults, used
    # when the dimension is not on the LUT grid
    geometry_default_keys = {
        "solar_zenith": "solzen",
        "observer_zenith": "viewzen",
        "relative_azimuth": "relaz",
        "observer_altitude_km": "alt",
        "surface_elevation_km": "elev",
    }

    # Single wavelength file name for monochromatic runs
    monochromatic_wl_file_name = "wl{k:03d}.txt"

    # Fine-grid points processed at once in readSim and the sphalb stage
    fine_chunk_points = 20000

    # LUT keys stored as band-averaged radiance (rdn mode): SRF average
    # of E0 mu_s / pi times the dimensionless term
    rdn_keys = (
        "rhoatm",
        "rhoatm_Q",
        "rhoatm_U",
        "dir-dir",
        "dif-dir",
        "dir-dif",
        "dif-dif",
        "tot-difQ",
    )

    # LUT keys stored dimensionless: SRF x E0 weighted averages
    transm_keys = (
        "transm_down_dir",
        "transm_down_dif",
        "transm_up_dir",
        "transm_up_dif",
        "transm_up_Q",
    )

    # Conventions of the stored LUT, written to its "rtsos_conventions"
    # attribute (JSON) by postSim. U sign and frame checked against
    # rtsos_rao_dg (single-scattering Rayleigh, mirrored azimuths).
    lut_conventions = {
        "conventions_version": 2,
        "rt_mode": (
            "rdn: rhoatm, rhoatm_Q, rhoatm_U, dir-dir, dif-dir, dir-dif, "
            "dif-dif and tot-difQ are band-averaged radiances in uW cm-2 nm-1 sr-1 "
            "for the LUT's day of year: the sensor response average of "
            "E0 mu_s / pi times the dimensionless term, formed on the gas file's "
            "wavelength grid (coupled terms as monochromatic products). "
            "transm_* are dimensionless, averaged with response x E0 weights; sphalb "
            "is dimensionless, averaged with the surface-term weights response x "
            "E0 mu_s / pi x T_down T_up (so it reproduces the band surface radiance "
            "to first order in sphalb rho). solar_irr is the response average of E0"
        ),
        "path": (
            "rhoatm, rhoatm_Q, rhoatm_U: path radiance (black surface) at the "
            "sensor, with gas: gas factor weighted by each layer's single-scattering "
            "share of the signal, P11 weights for I, |P12| weights for Q and U"
        ),
        "transmittances": (
            "transm_down_*: sun to surface (full column), gas along the sun path. "
            "transm_up_*: surface to sensor, radiance at the sensor per unit "
            "isotropic surface-leaving radiance, gas along the view path. sphalb: "
            "spherical albedo of the full column, gas by 2 E3 weights, band-averaged "
            "with the surface-term weights. Surface "
            "model: L = rhoatm + (sum of coupled terms) rho / (1 - sphalb rho)"
        ),
        "coupled": (
            "dir-dir, dif-dir, dir-dif, dif-dif: E0 mu_s / pi T_down_x T_up_y "
            "(x, y = direct or diffuse, gas included) averaged after forming the "
            "product. With multipart_transmittance false (1c mode), "
            "transm_down_dif instead holds their sum, in radiance units; "
            "the LUT attribute rtsos_multipart_transmittance records which"
        ),
        "transm_up_Q": (
            "Q at the sensor per unit unpolarized isotropic surface-leaving "
            "radiance (polarization the surface term acquires on the way up), in "
            "the Stokes frame below; its U is zero by symmetry. Dimensionless. "
            "tot-difQ: E0 mu_s / pi (T_down_dir + T_down_dif) transm_up_Q, averaged "
            "after forming the product (radiance units)"
        ),
        "solar_zenith": "degrees from the local zenith",
        "observer_zenith": (
            "degrees from the local zenith of the line of sight from the surface "
            "to the sensor (0 = nadir view); ISOFIT values > 90 are converted to 180 - theta"
        ),
        "relative_azimuth": (
            "degrees, 0 to 180. 0 = backscatter: the sensor lies in the sun's "
            "azimuth as seen from the surface. Sense: the sensor lies "
            "relative_azimuth degrees COUNTERCLOCKWISE (viewed from above) from "
            "the sun's azimuth. RTSOS azimuth = 180 - relative_azimuth (RTSOS 0 = "
            "glint side)"
        ),
        "stokes_frame": (
            "Q and U in the meridian plane of the light travelling from the "
            "surface to the sensor (the plane containing the line of sight and the "
            "local vertical). Q = I_theta - I_phi, with theta_hat the direction of "
            "increasing view zenith and phi_hat the direction of increasing azimuth "
            "(counterclockwise viewed from above); U positive at +45 degrees from "
            "theta_hat towards phi_hat. V is not stored"
        ),
        "u_sign_for_scenes": (
            "The LUT holds U for the counterclockwise side only. With ISOFIT obs "
            "azimuths (solar_azimuth: towards the sun, observer_azimuth: from the "
            "surface towards the sensor, both clockwise from north): U_scene = "
            "+U_LUT if (solar_azimuth - observer_azimuth) mod 360 is in (0, 180), "
            "-U_LUT if it is in (180, 360), 0 at 0 or 180. I and Q are unchanged"
        ),
        "instrument_frame": (
            "Q and U must be rotated from the meridian frame to the instrument's "
            "polarization axes per pixel (by twice the angle between them) before "
            "applying instrument polarization sensitivity"
        ),
        "observer_altitude_km": (
            "km above sea level; values at or above the atmosphere profile top "
            "(120 km) mean top of atmosphere"
        ),
        "surface_elevation_km": "km above sea level; the atmosphere profile is cut there",
        "aot550": (
            "aerosol optical depth at 550 nm, total column. A LUT has either the "
            "dimension AOT550 (split between the modes in the Mie table's own "
            "proportion, rtsos_provenance native_fine_share) or AOT550_FINE and "
            "AOT550_COARSE, the optical depths at 550 nm of the fine and coarse "
            "modes (AOT550 = their sum)"
        ),
        "wavelength": "nm",
    }

    def __init__(self, full_config, **kwargs):
        self.config = full_config.forward_model.atmosphere
        self.engine_config = full_config.forward_model.atmosphere.engine

        # Simulation directories: created in preSim, which runs only when the
        # LUT is built (a prebuilt LUT is loaded without sim_path)
        sim_path = self.config.sim_path
        self.sim_path = Path(sim_path) if sim_path else None
        if self.sim_path is not None:
            # RT runs and sphalb files depend on the aerosol: one folder each,
            # so builds with different aerosols can share a sim_path
            aerosol = self.aerosol_folder.format(
                aerosol_model=self.engine_config.aerosol_model,
                fmf=self.engine_config.fine_mode_fraction,
                rh=self.engine_config.relative_humidity,
            )
            self.mie_dir = self.sim_path / "mie"
            self.run_dir = self.sim_path / "runs" / aerosol
            self.sphalb_dir = self.sim_path / "sphalb" / aerosol

        grid = self.engine_config.grid
        self.rt_wl = self.log_grid(grid.start_nm, grid.end_nm, grid.n)

        # RTSOS's own data (atmosphere profiles, CH4 profile, O3 and NO2
        # cross sections) and the gas file; the gas file is opened in preSim
        self.gas_dir = Path(self.engine_config.data_dir)
        self.gas_file_path = Path(self.engine_config.gas_file)

        # Parse template file
        self.template = json_load_ascii(self.config.engine.template_file)["MODTRAN"]
        self.modtran_geom = self.template[0]["MODTRANINPUT"]["GEOMETRY"]
        self.modtran_atmos = self.template[0]["MODTRANINPUT"]["ATMOSPHERE"]["M1"]

        # Set atmosphere profile
        # Atmosphere profile for the template's MODTRAN atmosphere (M1)
        atm = self.modtran_atmos.strip().upper()
        if atm not in self.profile_files:
            raise ValueError(
                f"No RTSOS profile for MODTRAN atmosphere {atm!r}; "
                f"supported: {', '.join(self.profile_files)}"
            )
        self.profile_file = self.profile_files[atm]

        atmmod_dir = self.gas_dir / "atmmod"
        longest = max(
            (
                f"{atmmod_dir}/{name}"
                for name in (self.profile_file, self.ch4_profile_file)
            ),
            key=len,
        )
        if len(longest) > self.max_path_length:
            raise ValueError(
                f"RTSOS reads profile paths into {self.max_path_length} characters; "
                f"{longest} is too long. Use a shorter data_dir."
            )

        for name in (self.profile_file, self.ch4_profile_file):
            if not (atmmod_dir / name).is_file():
                raise FileNotFoundError(
                    f"RTSOS profile {atmmod_dir / name} not found; "
                    f"check data_dir ({self.gas_dir})"
                )

        self.profile_path = str(atmmod_dir / self.profile_file)

        self._template_defaults = self.template_defaults(
            self.config.engine.template_file
        )
        super().__init__(full_config, **kwargs)

        # transm_down_dif holds the total surface term in 1c mode
        built = getattr(self.lut, "attrs", {}).get("rtsos_multipart_transmittance")
        wanted = "true" if self.config.multipart_transmittance else "false"
        if built is not None and str(built).lower() != wanted:
            raise ValueError(
                f"LUT built with multipart_transmittance {built}, config has {wanted}: "
                "transm_down_dif differs between the two; rebuild the LUT"
            )

    def preSim(self):
        """
        Everything the LUT needs before ISOFIT's per-point stage, the heavy
        parts as Ray tasks: the gas file and the fine grid (checked first, so
        a bad file or band range fails before any RT run), geometry and AOT
        from the LUT grid (else the template), the Mie table, all RTSOS runs,
        gas optical depths on the fine grid, solar irradiance and band
        quadrature, and the spherical albedo with gas. Finished results in
        ``sim_path`` are reused.
        """
        if self.sim_path is None:
            raise ValueError("sim_path is required to build an RTSOS LUT")
        for folder in (self.mie_dir, self.run_dir):
            folder.mkdir(parents=True, exist_ok=True)

        # Gas file and fine grid: the file's wavelengths inside the band
        # windows, which must lie within both the file and the RT grid
        gas_file = GasFile(self.gas_file_path)
        self.gas_source = gas_file.source
        self.gas_provenance = {
            **gas_file.provenance(),
            "absorbers": self.absorbers(gas_file),
        }
        limits_nm = (
            max(gas_file.wl_nm[0], self.rt_wl[0]),
            min(gas_file.wl_nm[-1], self.rt_wl[-1]),
        )
        self.gas_windows = self.band_windows(self.wl, self.fwhm, limits_nm)
        self.fine_wl = self.fine_wavelength_grid(gas_file.wl_nm, self.gas_windows)

        # Aerosol: AOT550, or the fine and coarse optical depths
        self.aerosol_keys = self.lut_aerosol_keys(self.lut_grid)

        # Geometry and aerosol: LUT grid values where a dimension, else the
        # template's single value
        self.lut_geometry = {}
        for key, default in {
            **self.geometry_default_keys,
            **{key: key for key in self.aerosol_keys},
        }.items():
            if key in self.lut_grid:
                values = self.lut_grid[key]
            elif default in self._template_defaults:
                values = self._template_defaults[default]
            else:
                raise ValueError(
                    f"{key} is neither a LUT dimension nor in the template "
                    f"({self.config.engine.template_file})"
                )
            self.lut_geometry[key] = np.atleast_1d(np.asarray(values, dtype=float))

        # Cache top of atmospheric profile and detector position
        self.profile_top_km = float(self.layer_profile(None, None).z_km[-1])
        self.detector_km = self.detector_altitudes(
            self.lut_geometry, self.profile_top_km
        )

        # Finished runs are reused only if made with the same settings
        self.check_rt_settings(self.run_dir, self.rt_settings())

        # Construct the aerosol scattering table: each mode's optics
        self.aerosol_modes = self.build_mie_table(
            self.gas_dir,
            self.profile_file,
            self.mie_dir,
            self.engine_config.mie_table_file,
            self.rt_wl,
            aerosol_model=self.engine_config.aerosol_model,
            fmf=self.engine_config.fine_mode_fraction,
            rh=self.engine_config.relative_humidity,
        )
        if self.aerosol_keys == self.mode_aot_keys:
            model = self.engine_config.aerosol_model
            if model not in self.mode_split_models:
                raise ValueError(
                    f"{' and '.join(self.mode_aot_keys)} need an aerosol model whose fine "
                    f"and coarse modes split cleanly ({', '.join(map(str, self.mode_split_models))}); "
                    f"got aerosol_model {model}. Use AOT550 instead"
                )
            self.aerosol_modes.check_split()

        # Rayleigh phase matrix on the RT grid (small)
        self.rayleigh_phmx = self.rayleigh_phase_matrix(
            self.aerosol_modes.angle_deg,
            self.rayleigh_depolarization(self.rayleigh_king_factor(self.rt_wl)),
        )

        # All monochromatic RTSOS (rtsos_rao_dg) runs
        self.monochromatic_rt()

        # Gas optical depth per layer on the fine grid
        self.gas_stage()

        # Solar irradiance on the fine grid and the band quadrature
        self.solar_stage()

        # Band-averaged spherical albedo with gas, per (aerosol, H2O, elevation)
        self.sphalb_stage()

        return {
            "coszen": np.cos(np.radians(self.modtran_geom["PARM2"])),
            "solzen": self.modtran_geom["PARM2"],
            "solar_irr": self.solar_irr_sensor,
        }

    def rt_settings(self) -> dict:
        """
        Everything that changes the RT runs in ``run_dir`` besides the aerosol
        optical depths and surface elevation (which name each run): RT
        wavelengths, profile, aerosol, albedo of the second run, numerics and
        geometry. JSON-ready.
        """
        config = self.engine_config
        return {
            "rt_wavelengths_nm": [float(wl) for wl in self.rt_wl],
            "profile": self.profile_file,
            "aerosol_keys": list(self.aerosol_keys),
            "aerosol_model": config.aerosol_model,
            "fine_mode_fraction": config.fine_mode_fraction,
            "relative_humidity": config.relative_humidity,
            "aerosol_scale_height_km": config.aerosol_scale_height_km,
            "albedo": config.albedo_alpha,
            "numerics": {
                name: getattr(config.numerics, name)
                for name in ("ncol", "nquad_a", "nquad_o", "maxlord", "maxmord")
            },
            "detector_km": [float(alt) for alt in self.detector_km],
            **{
                key: [float(value) for value in self.lut_geometry[key]]
                for key in ("solar_zenith", "observer_zenith", "relative_azimuth")
            },
        }

    @staticmethod
    def check_rt_settings(folder: Path, settings: dict) -> None:
        """
        Record ``settings`` in ``folder/rt_settings.json``, or, if the file
        exists, check that they match it.

        Raises
        ------
        ValueError
            If the folder's runs were made with other settings.
        """
        path = folder / "rt_settings.json"
        settings = json.loads(json.dumps(settings))
        if path.is_file():
            found = json.loads(path.read_text())
            differ = sorted(
                key
                for key in settings.keys() | found.keys()
                if settings.get(key) != found.get(key)
            )
            if differ:
                raise ValueError(
                    f"{folder} holds RT runs made with other settings ({', '.join(differ)}): "
                    "delete it or use a fresh sim_path"
                )
            return
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(settings, indent=1) + "\n")
        tmp.replace(path)

    def solar_stage(self) -> None:
        """
        Solar irradiance E0 (uW cm-2 nm-1, scaled to the LUT's day of year;
        BaseAtmosphere corrects to the scene's day later) on the fine grid,
        the sensor-band quadrature, and the band-averaged E0 for the LUT's
        solar_irr (the same response average as the rdn terms).
        """
        self.path_solar = self.config.irradiance_file or env.path(
            "data", "oci", "tsis_f0_0p1.txt"
        )
        solar_data = np.loadtxt(self.path_solar)
        wl_solar = solar_data[:, 0].T
        solar_irr = solar_data[:, 1].T

        # Convert to uW cm-2 nm-1 by the magnitude of the peak
        peak = np.nanmax(solar_irr)
        if peak > 300.0:
            solar_irr = solar_irr / 10.0
        elif 3.0 < peak < 30.0:
            solar_irr = solar_irr * 10.0
        elif 0.3 < peak < 3.0:
            solar_irr = solar_irr * 100.0
        elif 30.0 < peak < 300.0:
            pass  # already uW cm-2 nm-1 (peak ~ 200)
        else:
            raise ValueError("Verify units of solar irradiance are in uW/nm/cm2.")

        # File irradiance is at 1 AU; scale it to the LUT's day of year
        self.esd = load_esd()
        solar_irr = solar_irr / self.esd[self.dayofyear - 1, 1] ** 2

        if self.fine_wl[0] < wl_solar.min() or self.fine_wl[-1] > wl_solar.max():
            raise ValueError(
                f"Irradiance file {self.path_solar} covers {wl_solar.min():g}-"
                f"{wl_solar.max():g} nm; the bands need {self.fine_wl[0]:g}-{self.fine_wl[-1]:g} nm"
            )
        order = np.argsort(wl_solar)
        self.solar_fine = np.interp(self.fine_wl, wl_solar[order], solar_irr[order])
        self.band_quad = self.band_quadrature(
            self.fine_wl, self.wl, self.fwhm, self.band_window_fwhm
        )
        self.band_response_sum = np.array(
            [np.sum(weights) for _, _, weights in self.band_quad]
        )
        self.band_solar_sum = np.array(
            [
                np.sum(weights * self.solar_fine[start:stop])
                for start, stop, weights in self.band_quad
            ]
        )
        self.solar_irr_sensor = self.band_solar_sum / self.band_response_sum

    def monochromatic_rt(self) -> None:
        """
        RT stage: the R0 and R-alpha runs of every (aerosol, surface
        elevation) at every RT wavelength, one Ray task each. Finished runs
        are skipped.

        With ``configure_and_exit``, the RTSOS inputs are written but not run.
        """
        sza, vza, rtsos_azimuth = self.modtran_to_rtsos_angles(
            self.lut_geometry["solar_zenith"],
            self.lut_geometry["observer_zenith"],
            self.lut_geometry["relative_azimuth"],
        )

        angle_deg = self.aerosol_modes.angle_deg
        jobs, skipped = [], 0
        for elev in self.lut_geometry["surface_elevation_km"]:
            layers = self.layer_profile(elev, self.detector_km)
            tau_r = self.rayleigh_layer_tau(layers, self.rt_wl)
            aerosol_fraction = self.aerosol_layer_fraction(
                layers.z_km, self.engine_config.aerosol_scale_height_km
            )

            for state in self.aerosol_states():
                aot_fine, aot_coarse = self.mode_aots(state)
                aerosol = self.aerosol_modes.optics(aot_fine, aot_coarse)
                point_sim_dir = self.run_dir / self.run_name(state, elev)
                for k, wl in enumerate(self.rt_wl):
                    result = point_sim_dir / self.monochromatic_wl_file_name.format(k=k)
                    if result.is_file():
                        skipped += 1
                        continue

                    # Rayleigh + aerosol optics per layer at this wavelength
                    optics = self.mix_layer_optics(
                        tau_r[:, k],
                        self.rayleigh_phmx[k],
                        aerosol["tau"][k],
                        aerosol["ssa"][k],
                        aerosol["phmx"][k],
                        aerosol_fraction,
                    )
                    jobs.append(
                        run_monochromatic_rt_task.remote(
                            exe=Path(env["rtsos-rao-dg-exe"]),
                            folder=point_sim_dir / f"wl{k:03d}",
                            result=result,
                            optics=optics,
                            layers=layers,
                            angle_deg=angle_deg,
                            wl_nm=float(wl),
                            detector_km=self.detector_km,
                            solar_zenith_deg=sza,
                            view_zenith_deg=vza,
                            azimuth_deg=rtsos_azimuth,
                            albedo=self.engine_config.albedo_alpha,
                            numerics=self.engine_config.numerics,
                            keep_raw=self.engine_config.keep_raw,
                            write_only=self.configure_and_exit,
                            attrs={
                                "aot550": float(aot_fine + aot_coarse),
                                "aot550_fine": float(aot_fine),
                                "aot550_coarse": float(aot_coarse),
                                "surface_elevation_km": float(elev),
                            },
                        )
                    )
        Logger.info(f"RT stage: {len(jobs)} runs to do, {skipped} already finished")
        ray.get(jobs)
        Logger.info("RT stage finished")

    def h2o_values(self) -> list[float | None]:
        """H2O columns (g cm-2) the LUT needs: the H2OSTR grid, else the
        template's H2OSTR, else [None] (the profile's own column)."""
        if "H2OSTR" in self.lut_grid:
            return [float(value) for value in self.lut_grid["H2OSTR"]]
        if "H2OSTR" in self._template_defaults:
            return [float(self._template_defaults["H2OSTR"])]
        return [None]

    def gas_name(self, h2o_cm: float | None, elev: float) -> str:
        """Gas file name for one (H2O column, surface elevation)."""
        if h2o_cm is None:
            return f"h2onative_elev{elev:.3f}.h5"
        return self.gas_run_name.format(h2o=h2o_cm, surface_elevation_km=elev)

    def gas_key(self, point: np.ndarray) -> Path:
        """The point's gas file (from ``gas_stage``)."""
        values = self.point_values(point)
        h2o = values.get("H2OSTR", self.h2o_values()[0])
        return (
            self.sim_path / "gas" / self.gas_name(h2o, values["surface_elevation_km"])
        )

    def sphalb_key(self, point: np.ndarray) -> Path:
        """The point's spherical albedo with gas on the fine grid (from ``sphalb_stage``)."""
        return self.sphalb_dir / f"{self.run_key(point)}_{self.gas_key(point).stem}.h5"

    def gas_stage(self) -> None:
        """
        Gas optical depth per RT layer on the fine grid (``self.fine_wl``,
        from preSim), one file per (H2O column, surface elevation) in
        ``sim_path/gas``, as Ray tasks. H2O changes no RT run, so these files
        are all an H2O dimension costs. The layers are the RT runs' layers
        (same surface cut and detector boundaries), so readSim can pair them.
        Finished files are reused if they came from the same gas file.
        Nothing is computed with ``configure_and_exit``.
        """
        co2 = self._template_defaults.get("CO2")
        ch4 = self._template_defaults.get("CH4")
        Logger.info(
            f"Gas stage: {self.fine_wl.size} fine wavelengths in {len(self.gas_windows)} window(s); "
            f"CO2 {co2 or 'profile'} ppm, CH4 {ch4 or 'profile'} ppm"
        )
        if self.configure_and_exit:
            return

        jobs, skipped = [], 0
        for elev in self.lut_geometry["surface_elevation_km"]:
            layers = self.layer_profile(elev, self.detector_km)
            for h2o in self.h2o_values():
                result = self.sim_path / "gas" / self.gas_name(h2o, elev)
                if result.is_file():
                    self.check_gas_source(result, self.gas_source)
                    skipped += 1
                    continue
                jobs.append(
                    run_gas_task.remote(
                        result=result,
                        layers=layers,
                        gas_file=self.gas_file_path,
                        gas_dir=self.gas_dir,
                        wl_nm=self.fine_wl,
                        h2o_cm=h2o,
                        co2_ppm=co2,
                        ch4_ppm=ch4,
                        attrs={
                            "surface_elevation_km": float(elev),
                            "h2ostr": float("nan") if h2o is None else float(h2o),
                        },
                    )
                )
        Logger.info(
            f"Gas stage: {len(jobs)} files to compute, {skipped} already finished"
        )
        ray.get(jobs)
        Logger.info("Gas stage finished")

    def rt_grid_optics(self, elev: float, state: dict) -> tuple:
        """
        Gas-free layer optics on the RT grid for the gas weights, for one
        aerosol ``state`` (``aerosol_states``): layers, Rayleigh and aerosol
        optical depth per layer (n_layer, n_rt), and the aerosol
        single-scattering albedo (n_rt) and phase matrix (n_rt, n_angle, 6),
        as in ``monochromatic_rt``.
        """
        layers = self.layer_profile(elev, self.detector_km)
        tau_r = self.rayleigh_layer_tau(layers, self.rt_wl)
        aerosol_fraction = self.aerosol_layer_fraction(
            layers.z_km, self.engine_config.aerosol_scale_height_km
        )
        aerosol = self.aerosol_modes.optics(*self.mode_aots(state))
        tau_a = aerosol_fraction[:, None] * aerosol["tau"][None, :]
        return layers, tau_r, tau_a, aerosol["ssa"], aerosol["phmx"]

    @classmethod
    def lut_aerosol_keys(cls, lut_grid: dict) -> tuple[str, ...]:
        """
        The aerosol LUT dimensions: ``mode_aot_keys`` if both are on the LUT
        grid, else ``aot_key``.

        Raises
        ------
        ValueError
            If only one of ``mode_aot_keys`` is on the grid, or they are
            together with ``aot_key``.
        """
        modes = [key for key in cls.mode_aot_keys if key in lut_grid]
        if not modes:
            return (cls.aot_key,)
        if len(modes) == 1:
            raise ValueError(
                f"LUT grid has {modes[0]} without "
                f"{[key for key in cls.mode_aot_keys if key not in modes][0]}; give both"
            )
        if cls.aot_key in lut_grid:
            raise ValueError(
                f"LUT grid has {cls.aot_key} together with {' and '.join(cls.mode_aot_keys)}; "
                "give either the total or the two modes"
            )
        return cls.mode_aot_keys

    def aerosol_states(self) -> list[dict]:
        """Every aerosol state of the LUT: {aerosol key: value}, over the
        product of the aerosol dimensions."""
        axes = [self.lut_geometry[key] for key in self.aerosol_keys]
        return [
            dict(zip(self.aerosol_keys, (float(value) for value in values)))
            for values in itertools.product(*axes)
        ]

    def mode_aots(self, state: dict) -> tuple[float, float]:
        """Fine and coarse optical depths at 550 nm of an aerosol state."""
        if self.aot_key in state:
            return self.aerosol_modes.split(state[self.aot_key])
        return tuple(float(state[key]) for key in self.mode_aot_keys)

    def run_name(self, state: dict, elev: float) -> str:
        """Run folder name of an aerosol state at a surface elevation."""
        if self.aot_key in state:
            return self.point_run_name.format(
                aot550=state[self.aot_key], surface_elevation_km=elev
            )
        fine, coarse = (state[key] for key in self.mode_aot_keys)
        return self.mode_run_name.format(
            aot_fine=fine, aot_coarse=coarse, surface_elevation_km=elev
        )

    def sphalb_stage(self) -> None:
        """
        Spherical albedo with gas (2 E3 layer weights) on the fine grid for
        every (aerosol, H2O, elevation), as Ray tasks. It does not depend on the
        geometry, and E3 is costly, so it is computed once here; readSim
        band-averages it with each point's surface-term weights. Finished
        files are skipped; nothing with configure_and_exit.
        """
        if self.configure_and_exit:
            return
        jobs, skipped = [], 0
        for elev in self.lut_geometry["surface_elevation_km"]:
            for state in self.aerosol_states():
                run_name = self.run_name(state, elev)
                _, tau_r, tau_a, ssa_a, _ = self.rt_grid_optics(elev, state)
                for h2o in self.h2o_values():
                    gas_file = self.sim_path / "gas" / self.gas_name(h2o, elev)
                    result = self.sphalb_dir / f"{run_name}_{gas_file.stem}.h5"
                    if result.is_file():
                        self.check_gas_source(result, self.gas_source)
                        skipped += 1
                        continue
                    jobs.append(
                        run_sphalb_task.remote(
                            result=result,
                            run_folder=self.run_dir / run_name,
                            n_rt=self.rt_wl.size,
                            gas_file=gas_file,
                            tau_r=tau_r,
                            tau_a=tau_a,
                            ssa_a=ssa_a,
                            rt_wl=self.rt_wl,
                            chunk_points=self.fine_chunk_points,
                        )
                    )
        Logger.info(f"sphalb stage: {len(jobs)} to compute, {skipped} already finished")
        ray.get(jobs)

    @staticmethod
    def rt_sphalb(run: dict) -> np.ndarray:
        """Gas-free spherical albedo on the RT grid from a parsed run, with the
        vSmartMOM-style guards (0 where no light reaches the surface, clipped to [0, 1]).
        """
        surface, ra_sun = -1, run["ra_sun_index"]
        e_surface_black = run["r0_e_down"][:, surface, ra_sun]
        e_surface_lambertian = run["ra_e_down"][:, surface, 0]
        lit = e_surface_lambertian > np.finfo(float).eps
        safe = np.where(lit, e_surface_lambertian, 1.0)
        sphalb = np.where(lit, (1.0 - e_surface_black / safe) / run["albedo"], 0.0)
        return np.clip(sphalb, 0.0, 1.0)

    @classmethod
    def write_sphalb(
        cls,
        result: Path,
        run_folder: Path,
        n_rt: int,
        gas_file: Path,
        tau_r: np.ndarray,
        tau_a: np.ndarray,
        ssa_a: np.ndarray,
        rt_wl: np.ndarray,
        chunk_points: int,
    ) -> Path:
        """
        Spherical albedo with gas on the fine grid for one (AOT, H2O,
        elevation): S (RT grid, gas-free) interpolated to the fine grid, times
        sum_l w_l [2 E3(tau_g(0->l))]^2 with the layer weights interpolated
        likewise. HDF5 (dataset ``sphalb``, the gas file's ``wl_nm``), written
        to a temporary file and renamed; skipped if ``result`` exists.
        """
        if result.is_file():
            return result
        sphalb_rt = cls.rt_sphalb(cls.read_run(run_folder, n_rt))
        weights_rt = cls.sphalb_weights(tau_r, tau_a, ssa_a)
        ln_wl_rt = np.log(rt_wl)
        result.parent.mkdir(parents=True, exist_ok=True)
        tmp = result.with_name(result.name + ".tmp")
        with h5py.File(gas_file, "r") as gas, h5py.File(tmp, "w") as out:
            fine_wl = gas["wl_nm"][()]
            sphalb = out.create_dataset(
                "sphalb",
                shape=fine_wl.shape,
                dtype="f8",
                chunks=(min(fine_wl.size, 65536),),
                compression="lzf",
            )
            for chunk_start in range(0, fine_wl.size, chunk_points):
                chunk_stop = min(chunk_start + chunk_points, fine_wl.size)
                ln_wl_chunk = np.log(fine_wl[chunk_start:chunk_stop])
                tau_g = gas["tau"][:, chunk_start:chunk_stop].astype(float)
                gas_factor = cls.sphalb_gas_factor(
                    cls.to_fine(ln_wl_rt, weights_rt, ln_wl_chunk, log=False), tau_g
                )
                sphalb[chunk_start:chunk_stop] = (
                    cls.to_fine(ln_wl_rt, sphalb_rt, ln_wl_chunk) * gas_factor
                )
            out["wl_nm"] = fine_wl
            out.attrs.update(
                {
                    "run": run_folder.name,
                    "gas_file": gas_file.name,
                    "gas_source": gas.attrs.get("gas_source", ""),
                    "description": "spherical albedo with gas on the fine grid",
                }
            )
        tmp.replace(result)
        return result

    @staticmethod
    def band_sphalb(
        sphalb_coupled_sum: np.ndarray,
        coupled_sum: np.ndarray,
        sphalb_solar_sum: np.ndarray,
        solar_sum: np.ndarray,
        f0_sum: np.ndarray,
    ) -> np.ndarray:
        """
        Band-averaged spherical albedo: S averaged with the surface-term
        weights (response x E0 mu_s / pi x T_down T_up, the sum of the coupled
        terms), so that the band surface radiance is reproduced to first order
        in S rho. Where the band average of T_down T_up is below 1e-10 (no light
        reaches the surface and back), the response x E0 average instead.
        """
        lit = coupled_sum > 1e-10 * f0_sum
        weighted = sphalb_coupled_sum / np.where(lit, coupled_sum, 1.0)
        return np.where(lit, weighted, sphalb_solar_sum / solar_sum)

    @staticmethod
    def add_to_band_sums(
        sums: dict, values: dict, quad: list, chunk_start: int, chunk_stop: int
    ) -> None:
        """
        Add one chunk of the fine grid (indices chunk_start:chunk_stop) to the
        band sums: for each band in ``quad`` (``band_quadrature``) and key,
        ``sums[key][band] += sum(weights * values[key])`` over the band's points
        inside the chunk.
        """
        for band, (band_start, band_stop, weights) in enumerate(quad):
            start, stop = max(band_start, chunk_start), min(band_stop, chunk_stop)
            if start >= stop:
                continue
            band_weights = weights[start - band_start : stop - band_start]
            for key, value in values.items():
                sums[key][band] += (
                    band_weights @ value[start - chunk_start : stop - chunk_start]
                )

    def makeSim(self, point: np.ndarray, template_only: bool = False):
        """
        Nothing is executed. RTSOS runs geometry sweeps internally meaning that
        running individual points in the style of makeSim is much slower when
        treating each LUT point as independent full solves.
        """

    def readSim(self, point: np.ndarray) -> dict:
        """
        LUT quantities for one point, band-averaged with gas.

        1. Gas-free terms on the RT grid from the point's R0 and R-alpha run
           (RTSOS normalizes the sun to irradiance pi, so reflectance is
           radiance / mu_s):
           - path I, Q, U: R0 at the point's detector / mu_s;
           - down: total from R0's irradiance at the surface; direct
             exp(-tau_column / mu_s); diffuse the rest;
           - up: surface term of R-alpha (R-alpha - R0, same sun angle) per
             unit surface radiance albedo * E_alpha / pi, averaged over
             azimuth; direct exp(-tau_below_detector / mu_v); diffuse the rest.
           Guards as in vSmartMOM where no light reaches the surface.

        2. Gas weights on the RT grid: each layer's single-scattering share of
           the path signal, for I (P11) and for Q and U (|P12|).

        3. On the fine grid, chunk by chunk: RT-grid terms interpolated,
           gas factors from the point's gas file, products formed, then
           accumulated into the band averages:
               rdn keys as response averages of E0 mu_s / pi x term,
               transmittances as response x E0 weighted averages.

        4. Spherical albedo: the sphalb stage's fine-grid S with gas, averaged
           with the surface-term weights E0 mu_s / pi T_down T_up formed in
           step 3 (``band_sphalb``). In 1c mode ``transm_down_dif`` is
           replaced by the total surface term.
        """
        run = self.read_run(self.run_dir / self.run_key(point), self.rt_wl.size)
        det, sun, view, azimuth = self.geometry_index(point)
        values = self.point_values(point)

        mu_s = float(run["mu0"][sun])
        theta_v = np.radians(run["view_zenith_deg"][view])
        mu_v = float(np.cos(theta_v))
        ra_sun = run["ra_sun_index"]
        albedo = run["albedo"]
        stokes_black, stokes_lambertian = run["r0_stokes"], run["ra_stokes"]
        surface = -1

        # 1. Gas-free terms on the RT grid
        path = stokes_black[:, det, sun, view, azimuth] / mu_s  # (wl, IQUV)
        e_surface_black = run["r0_e_down"][:, surface]  # (wl, sun)
        tau_col = run["tau_column"]
        tau_det = run["tau_below_detector"][:, det]
        down_dif = np.maximum(
            e_surface_black[:, sun] / (np.pi * mu_s) - np.exp(-tau_col / mu_s), 0.0
        )
        e_surface_lambertian = run["ra_e_down"][:, surface, 0]
        lit = e_surface_lambertian > np.finfo(float).eps
        safe_e = np.where(lit, e_surface_lambertian, 1.0)
        up_dir_rt = np.exp(-tau_det / mu_v)
        # Surface-leaving radiance at the sensor per unit surface radiance (wl, azimuth, IQUV)
        surface_term = (
            stokes_lambertian[:, det, 0, view] - stokes_black[:, det, ra_sun, view]
        ) / (albedo * safe_e / np.pi)[:, None, None]
        up_total = np.where(lit, surface_term[..., 0].mean(axis=-1), up_dir_rt)
        up_dif = np.maximum(up_total - up_dir_rt, 0.0)
        up_q = np.where(lit, surface_term[..., 1].mean(axis=-1), 0.0)

        # 2. Gas weights: single-scattering share of each layer below the detector
        layers, tau_r, tau_a, ssa_a, aerosol_phmx = self.rt_grid_optics(
            values["surface_elevation_km"],
            {key: values[key] for key in self.aerosol_keys},
        )
        n_layer = tau_r.shape[0]
        if det == 0:
            det_level = n_layer
        else:
            det_level = int(np.argmin(np.abs(layers.z_km - self.detector_km[det - 1])))
        relaz = np.radians(values["relative_azimuth"])
        cos_scat = -mu_s * mu_v - np.sqrt(1.0 - mu_s**2) * np.sin(theta_v) * np.cos(
            relaz
        )
        scat_angle = float(np.degrees(np.arccos(np.clip(cos_scat, -1.0, 1.0))))
        angle_deg = self.aerosol_modes.angle_deg

        def element_at_scat_angle(phmx, column):
            """One phase-matrix element at the scattering angle, per RT wavelength."""
            return np.array(
                [
                    np.interp(scat_angle, angle_deg, wl_phmx[:, column])
                    for wl_phmx in phmx
                ]
            )

        p11, p12 = 0, 4  # columns in phase_matrix_elements
        w_i = self.path_weights(
            tau_r,
            tau_a,
            ssa_a,
            element_at_scat_angle(self.rayleigh_phmx, p11),
            element_at_scat_angle(aerosol_phmx, p11),
            mu_s,
            mu_v,
            det_level,
        )
        w_q = self.path_weights(
            tau_r,
            tau_a,
            ssa_a,
            np.abs(element_at_scat_angle(self.rayleigh_phmx, p12)),
            np.abs(element_at_scat_angle(aerosol_phmx, p12)),
            mu_s,
            mu_v,
            det_level,
        )
        if w_q is None:  # no polarized single scattering (exact backscatter)
            w_q = w_i

        # 3. Fine grid, chunk by chunk, into band sums
        ln_wl_rt = np.log(self.rt_wl)
        n_band = len(self.band_quad)
        sphalb_sums = ("sphalb_coupled", "sphalb_solar")
        sums = {
            key: np.zeros(n_band)
            for key in self.rdn_keys + self.transm_keys + sphalb_sums
        }
        gas_file, sphalb_file = self.gas_key(point), self.sphalb_key(point)
        with h5py.File(gas_file, "r") as h5, h5py.File(sphalb_file, "r") as h5_sphalb:
            fine_wl = h5["wl_nm"][()]
            for file, size in (
                (gas_file, fine_wl.size),
                (sphalb_file, h5_sphalb["sphalb"].size),
            ):
                if size != self.fine_wl.size:
                    raise ValueError(
                        f"{file} has a different fine grid than this build"
                    )
            for file, handle in ((gas_file, h5), (sphalb_file, h5_sphalb)):
                if handle.attrs.get("gas_source") != self.gas_source:
                    raise ValueError(
                        f"{file} was made from another gas file than this build"
                    )
            for chunk_start in range(0, fine_wl.size, self.fine_chunk_points):
                chunk_stop = min(chunk_start + self.fine_chunk_points, fine_wl.size)
                ln_wl = np.log(fine_wl[chunk_start:chunk_stop])

                def fine(term, log=True):
                    return self.to_fine(ln_wl_rt, term, ln_wl, log=log)

                tau_g = h5["tau"][:, chunk_start:chunk_stop].astype(float)
                tau_g_to_level = np.cumsum(tau_g, axis=0)
                gas_down = np.exp(-tau_g_to_level[-1] / mu_s)
                gas_up = np.exp(
                    -(tau_g_to_level[det_level - 1] if det_level else 0.0) / mu_v
                )

                intensity = fine(path[:, 0])
                gas_path_i = self.path_gas_factor(
                    fine(w_i, log=False), tau_g, mu_s, mu_v, det_level
                )
                gas_path_q = self.path_gas_factor(
                    fine(w_q, log=False), tau_g, mu_s, mu_v, det_level
                )
                td_dir = np.exp(-fine(tau_col) / mu_s) * gas_down
                td_dif = fine(down_dif) * gas_down
                tu_dir = np.exp(-fine(tau_det) / mu_v) * gas_up
                tu_dif = fine(up_dif) * gas_up
                tu_q = fine(up_q, log=False) * gas_up

                solar = self.solar_fine[chunk_start:chunk_stop]
                f0 = solar * mu_s / np.pi
                sphalb = h5_sphalb["sphalb"][chunk_start:chunk_stop]
                surface_term = f0 * (td_dir + td_dif) * (tu_dir + tu_dif)
                chunk_values = {
                    "rhoatm": f0 * intensity * gas_path_i,
                    "rhoatm_Q": f0
                    * intensity
                    * fine(path[:, 1] / path[:, 0], log=False)
                    * gas_path_q,
                    "rhoatm_U": f0
                    * intensity
                    * fine(path[:, 2] / path[:, 0], log=False)
                    * gas_path_q,
                    "dir-dir": f0 * td_dir * tu_dir,
                    "dif-dir": f0 * td_dif * tu_dir,
                    "dir-dif": f0 * td_dir * tu_dif,
                    "dif-dif": f0 * td_dif * tu_dif,
                    "tot-difQ": f0 * (td_dir + td_dif) * tu_q,
                    "transm_down_dir": solar * td_dir,
                    "transm_down_dif": solar * td_dif,
                    "transm_up_dir": solar * tu_dir,
                    "transm_up_dif": solar * tu_dif,
                    "transm_up_Q": solar * tu_q,
                    "sphalb_coupled": surface_term * sphalb,
                    "sphalb_solar": solar * sphalb,
                }
                self.add_to_band_sums(
                    sums, chunk_values, self.band_quad, chunk_start, chunk_stop
                )

        out = {}
        for key in self.rdn_keys:
            out[key] = sums[key] / self.band_response_sum
        for key in self.transm_keys:
            out[key] = sums[key] / self.band_solar_sum

        # 4. Spherical albedo, with the surface-term weights; 1c mode
        coupled_sum = sum(
            sums[key] for key in ("dir-dir", "dif-dir", "dir-dif", "dif-dif")
        )
        out["sphalb"] = self.band_sphalb(
            sums["sphalb_coupled"],
            coupled_sum,
            sums["sphalb_solar"],
            self.band_solar_sum,
            self.band_solar_sum * mu_s / np.pi,
        )
        if not self.config.multipart_transmittance:
            out["transm_down_dif"] = (
                out["dir-dir"] + out["dif-dir"] + out["dir-dif"] + out["dif-dif"]
            )
        return out

    @staticmethod
    def modtran_to_rtsos_angles(sza, vza, relative_azimuth):
        """
        Convert LUT angles (ISOFIT/MODTRAN conventions) to RTSOS's.

        solar zenith: unchanged.
        view zenith: values > 90 (MODTRAN OBSZEN, the line of sight from the
            sensor, 180 = nadir) become 180 - vza; RTSOS takes the upward
            zenith angle (0 = nadir view).
        relative azimuth: (180 - relative_azimuth) mod 360 (LUT 0 =
            backscatter, RTSOS 0 = glint side).
        """
        vza = np.where(vza > 90.0, 180.0 - vza, vza)
        relative_azimuth = np.mod(180.0 - relative_azimuth, 360.0)

        return sza, vza, relative_azimuth

    @staticmethod
    def detector_altitudes(axes: dict, profile_top_km: float) -> list[float]:
        """
        Detector altitudes besides TOA and surface: the
        ``observer_altitude_km`` values below the profile top, highest first.
        Values at or above the top mean TOA.

        Raises
        ------
        ValueError
            If an observer altitude is not above every surface elevation.
        """
        alt = axes["observer_altitude_km"]
        low = alt[alt < profile_top_km]
        surface = axes["surface_elevation_km"].max()
        if np.any(low <= surface):
            raise ValueError(
                f"observer_altitude_km {low[low <= surface].tolist()} not above "
                f"surface_elevation_km {surface}"
            )
        return sorted(set(low.tolist()), reverse=True)

    def point_values(self, point: np.ndarray) -> dict:
        """The point as {LUT dimension: value}, plus template geometry values."""
        values = {key: axis[0] for key, axis in self.lut_geometry.items()}
        values.update(zip(self.lut_names, (float(value) for value in point)))
        return values

    def run_key(self, point: np.ndarray) -> str:
        """
        Name of the point's RT run: everything that changes the RTSOS
        atmosphere within the aerosol's folder, i.e. the aerosol optical
        depths and surface elevation. H2O and the geometry do not, since gas
        is applied outside the RT; gas inside the RT would add H2O here.
        """
        values = self.point_values(point)
        return self.run_name(
            {key: values[key] for key in self.aerosol_keys},
            values["surface_elevation_km"],
        )

    def geometry_index(self, point: np.ndarray) -> tuple[int, int, int, int]:
        """
        Indices of the point's detector, sun angle, view zenith and azimuth in
        its run's arrays. Detectors in file order: TOA, ``detector_km``
        (highest first), surface.
        """
        values = self.point_values(point)

        def index(axis, value, name):
            hit = np.flatnonzero(np.isclose(axis, value, rtol=0.0, atol=1e-6))
            if hit.size == 0:
                raise ValueError(
                    f"{name} {value} is not on the run's axis {np.asarray(axis).tolist()}"
                )
            return int(hit[0])

        alt = values["observer_altitude_km"]
        if alt >= self.profile_top_km:
            det = 0
        else:
            det = 1 + index(self.detector_km, alt, "observer_altitude_km")
        geometry = self.lut_geometry
        return (
            det,
            index(geometry["solar_zenith"], values["solar_zenith"], "solar_zenith"),
            index(
                geometry["observer_zenith"],
                values["observer_zenith"],
                "observer_zenith",
            ),
            index(
                geometry["relative_azimuth"],
                values["relative_azimuth"],
                "relative_azimuth",
            ),
        )

    def postSim(self):
        """
        LUT attributes as JSON: conventions (``lut_conventions``) in
        ``rtsos_conventions``, and how the LUT was made (RTSOS executable,
        profile, RT grid, aerosol, numerics) in ``rtsos_provenance``.
        """
        self.lut_run_params = {
            "rtsos_rao_dg": str(env["rtsos-rao-dg-exe"]),
            "profile": self.profile_file,
            "rt_wavelengths_nm": [float(wl) for wl in self.rt_wl],
            "detector_km": self.detector_km,
            "aerosol_model": self.engine_config.aerosol_model,
            "fine_mode_fraction": self.aerosol_modes.fine_mode_fraction,
            "aerosol_keys": list(self.aerosol_keys),
            "native_fine_share": self.aerosol_modes.native_fine_share,
            "mode_angstrom_exponent": {
                "wavelengths_nm": list(self.aerosol_modes.angstrom_nm),
                "fine": self.aerosol_modes.angstrom_f,
                "coarse": self.aerosol_modes.angstrom_c,
            },
            "relative_humidity": self.engine_config.relative_humidity,
            "aerosol_scale_height_km": self.engine_config.aerosol_scale_height_km,
            "albedo": self.engine_config.albedo_alpha,
            "gas": self.gas_provenance,
            "gas_band_window_fwhm": self.band_window_fwhm,
            "fine_wavelengths": int(self.fine_wl.size),
            "co2_ppm": self._template_defaults.get("CO2"),
            "ch4_ppm": self._template_defaults.get("CH4"),
            "irradiance_file": str(self.path_solar),
            "numerics": {
                name: getattr(self.engine_config.numerics, name)
                for name in ("ncol", "nquad_a", "nquad_o", "maxlord", "maxmord")
            },
        }

        self.rt_mode = "rdn"
        self.lut.setAttr("RT_mode", "rdn")
        self.lut.setAttr(
            "rtsos_multipart_transmittance",
            "true" if self.config.multipart_transmittance else "false",
        )
        self.lut.setAttr(
            "rtsos_conventions", json.dumps(self.lut_conventions, indent=1)
        )
        self.lut.setAttr(
            "rtsos_provenance",
            json.dumps(getattr(self, "lut_run_params", {}), indent=1),
        )

    @staticmethod
    def log_grid(start_nm: float, end_nm: float, n: int) -> np.ndarray:
        """
        Wavelengths evenly spaced in ln(wavelength), endpoints included.

        Parameters
        ----------
        start_nm, end_nm : float
            First and last wavelength (nm).
        n : int
            Number of points.

        Returns
        -------
        np.ndarray
            Wavelengths (nm).
        """
        return np.exp(np.linspace(np.log(start_nm), np.log(end_nm), n))

    @staticmethod
    def template_defaults(template_file: str) -> dict:
        """
        The scene's geometry, gas and aerosol values from the MODTRAN template
        apply_oe writes, under the engine's names (``geometry_default_keys``,
        ``AOT550``, ``H2OSTR``, ``CO2``, ``CH4``). Follows the mapping
        template_construction uses to recover scene means for a prebuilt LUT.
        preSim uses them for every quantity that is not a LUT dimension.

        Parameters
        ----------
        template_file : str or None
            Path to the MODTRAN template.

        Returns
        -------
        dict
            Values found in the template; keys absent from it are left out.
            AOT550 is always present (default 0.06).
        """
        if not template_file or not os.path.exists(template_file):
            return {}

        template = json_load_ascii(template_file)
        if "cases" in template:
            template = template["cases"][0]
        template = template["MODTRAN"][0]["MODTRANINPUT"]

        geometry = template.get("GEOMETRY", {})
        atmosphere = template.get("ATMOSPHERE", {})

        defaults = {
            "solzen": geometry.get("PARM2"),
            "viewaz": geometry.get("TRUEAZ"),
            "elev": template.get("SURFACE", {}).get("GNDALT"),
            "alt": geometry.get("H1ALT"),
            "CO2": atmosphere.get("CO2MX"),
            "CH4": atmosphere.get("CH4MX"),
            "H2OSTR": atmosphere.get("H2OSTR"),
        }

        # MODTRAN reports the observer zenith in its own convention
        obszen = geometry.get("OBSZEN")
        if obszen is not None:
            defaults["viewzen"] = 180.0 - obszen

        # With IPARM 12, PARM1 is the relative azimuth (the relative_azimuth
        # dimension's convention); with TRUEAZ it also gives the solar azimuth
        defaults["relaz"] = geometry.get("PARM1")
        trueaz, parm1 = geometry.get("TRUEAZ"), geometry.get("PARM1")
        if trueaz is not None and parm1 is not None:
            defaults["solaz"] = trueaz + parm1

        # MODTRAN carries the aerosol load as a visibility, not an AOT
        defaults["AOT550"] = 0.06

        vis = template.get("AEROSOLS", {}).get("VIS")
        if vis is not None:
            defaults["AOT550"] = units.vis_to_aod(vis)

        return {key: value for key, value in defaults.items() if value is not None}

    def layer_profile(
        self,
        surface_km: float | None = None,
        detector_km: list[float] | None = None,
    ) -> AtmosphereProfile:
        """
        Profile levels that bound the RT layers: the profile cut at the surface
        plus every detector altitude, since RTSOS detectors must sit on
        layer boundaries. Surface and TOA (the profile top) are always
        boundaries. All altitudes in km above sea level.

        Cutting inserts a level at ``surface_km`` and drops the levels below, so
        surface pressure and the air column fall with elevation. Inserted levels
        (surface, detectors): p and n_air log-linear in z, T linear, gases as
        mixing ratios (linear) times n_air. A value within ``level_tol_km`` of a
        profile level reuses it.

        Parameters
        ----------
        surface_km : float, optional
            Surface elevation; None or the profile bottom keeps the full profile.
        detector_km : list[float], optional
            Detector altitudes to add as boundaries (``self.detector_km``);
            None for the bare profile.

        Raises
        ------
        ValueError
            If the surface is outside [bottom, top) of the profile, or a
            detector is not strictly between the surface and the top.
        """
        data = np.loadtxt(self.profile_path, skiprows=2, comments="#", usecols=range(9))
        profile = AtmosphereProfile(*data[np.argsort(data[:, 0])].T)
        z_km, tol = profile.z_km, self.level_tol_km

        surface = z_km[0] if surface_km is None else float(surface_km)
        if not z_km[0] - tol <= surface < z_km[-1]:
            raise ValueError(
                f"Surface elevation {surface:g} km must lie in [{z_km[0]:g}, {z_km[-1]:g}) km "
                f"(the atmosphere profile)"
            )
        surface = max(surface, z_km[0])

        detectors = np.unique(np.asarray(detector_km or [], dtype=float))
        if detectors.size and (
            detectors.min() <= surface or detectors.max() >= z_km[-1]
        ):
            raise ValueError(
                f"Detector altitudes must lie inside the profile above the surface "
                f"({surface:g}, {z_km[-1]:g}) km (surface and TOA are always detectors); "
                f"got {detectors.tolist()}"
            )

        new_levels = np.append(detectors, surface)
        on_profile = np.isclose(
            new_levels[:, None], z_km[None, :], rtol=0.0, atol=tol
        ).any(axis=1)
        new_levels = new_levels[~on_profile]
        if new_levels.size:
            z_all = np.sort(np.concatenate([z_km, new_levels]))
            n_air = np.exp(np.interp(z_all, z_km, np.log(profile.n_air)))
            gases = {
                name: np.interp(z_all, z_km, getattr(profile, name) / profile.n_air)
                * n_air
                for name in ("n_o3", "n_o2", "n_h2o", "n_co2", "n_no2")
            }
            profile = AtmosphereProfile(
                z_km=z_all,
                p_mb=np.exp(np.interp(z_all, z_km, np.log(profile.p_mb))),
                t_k=np.interp(z_all, z_km, profile.t_k),
                n_air=n_air,
                **gases,
            )

        keep = profile.z_km >= surface - tol
        return AtmosphereProfile(
            **{
                name: getattr(profile, name)[keep]
                for name in profile.__dataclass_fields__
            }
        )

    @staticmethod
    def aerosol_layer_fraction(z_km: np.ndarray, scale_height_km: float) -> np.ndarray:
        """
        Fraction of the column aerosol optical depth in each layer (surface up)
        for an exponential aerosol profile with scale height
        ``scale_height_km``, measured from the lowest level (the surface).
        Normalized to sum to 1 so the layers add up to exactly the column AOD.

        Parameters
        ----------
        z_km : np.ndarray
            Level altitudes (n_layer + 1), ascending.
        scale_height_km : float
            Aerosol scale height.
        """
        z_km = np.asarray(z_km, dtype=float)
        above_level = np.exp(-(z_km - z_km[0]) / scale_height_km)
        fraction = above_level[:-1] - above_level[1:]

        return fraction / fraction.sum()

    @staticmethod
    def mix_layer_optics(
        rayleigh_tau: np.ndarray,
        rayleigh_phmx: np.ndarray,
        aerosol_tau: float,
        aerosol_ssa: float,
        aerosol_phmx: np.ndarray,
        aerosol_fraction: np.ndarray,
        gas_tau: np.ndarray | None = None,
    ) -> LayerOptics:
        """
        Per-layer optics at one wavelength from Rayleigh, aerosol and optional gas.

        tau_a = tau_aerosol * f_l (aerosol optical depth)
        tau = tau_R + tau_a (+ tau_g) (total optical depth)
        ssa = (tau_R + ssa_a tau_a) / tau (single-scattering albedo)
        F = (tau_R F_R + ssa_a tau_a F_a) / (tau_R + ssa_a tau_a) (phase matrix)

        Assumption: valid as is because the Mie and Rayleigh matrices
        share the normalization (1/2 integral of P11 over cos = 1) and the P12 sign.

        Parameters
        ----------
        rayleigh_tau : np.ndarray
            Rayleigh optical depth per layer (n_layer).
        rayleigh_phmx, aerosol_phmx : np.ndarray
            Phase matrices on the Mie angle grid (n_angle, 6).
        aerosol_tau, aerosol_ssa : float
            Column aerosol optical depth at this wavelength, and its
            single-scattering albedo (``AerosolModes.optics``).
        aerosol_fraction : np.ndarray
            Fraction of the column AOD per layer (n_layer).
        gas_tau : np.ndarray, optional
            Gas absorption optical depth per layer (n_layer). NOTE: Per layer
            gas absorption calculations are not implemented yet.
        """
        tau_r = np.asarray(rayleigh_tau, dtype=float)
        fraction = np.asarray(aerosol_fraction, dtype=float)

        tau_a = float(aerosol_tau) * fraction
        tau_scattering = tau_r + float(aerosol_ssa) * tau_a
        tau = tau_r + tau_a

        # Only with gas absorption inside the RT (not implemented)
        if gas_tau is not None:
            tau = tau + np.asarray(gas_tau, dtype=float)

        rayleigh_share = (tau_r / tau_scattering)[:, None, None]
        phmx = (
            rayleigh_share * np.asarray(rayleigh_phmx)[None]
            + (1.0 - rayleigh_share) * np.asarray(aerosol_phmx)[None]
        )

        return LayerOptics(tau=tau, ssa=tau_scattering / tau, phmx=phmx)


@ray.remote(num_cpus=1)
def run_mie_part(runner, exe: Path, inp: Path) -> Path:
    """
    One rtsos_GSFC_AC_LUT Mie-table run (one wavelength group), in the folder
    holding its input file. Returns that folder.
    """
    runner(exe, [inp.name], inp.parent)
    return inp.parent


@ray.remote(num_cpus=1)
def run_gas_task(**kwargs) -> Path:
    """
    One gas-stage task: layer gas optical depths for one (H2O column, surface
    elevation) (``RtsosRT.write_gas_tau``).
    """
    return RtsosRT.write_gas_tau(**kwargs)


@ray.remote(num_cpus=1)
def run_sphalb_task(**kwargs) -> Path:
    """
    One sphalb-stage task: spherical albedo with gas on the fine grid for one
    (AOT, H2O, elevation) (``RtsosRT.write_sphalb``).
    """
    return RtsosRT.write_sphalb(**kwargs)


@ray.remote(num_cpus=1)
def run_monochromatic_rt_task(**kwargs) -> Path:
    """
    One RT-stage task: R0 and R-alpha for one (run key, wavelength)
    (``RtsosRT.run_monochromatic_rt``). One rtsos_rao_dg process needs ~0.93 GB.
    """
    return RtsosRT.run_monochromatic_rt(**kwargs)


def run_executable(exe: Path, args: list[str], cwd: Path) -> None:
    """
    Run an RTSOS executable in ``cwd``, sending its output to the ISOFIT log.

    Output lines are logged at DEBUG as they arrive; on failure the last
    lines are logged at ERROR and included in the exception.

    Raises
    ------
    RuntimeError
        If the program exits with a non-zero status.
    """
    exe = Path(exe)
    cmd = [str(exe), *args]
    Logger.info(f"Running {exe.name} {' '.join(args)} in {cwd}")

    tail = []
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        # gfortran block-buffers piped output; this streams progress lines
        env={**os.environ, "GFORTRAN_UNBUFFERED_PRECONNECTED": "y"},
    ) as proc:
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                Logger.debug(f"[{exe.name}] {line}")
                tail = (tail + [line])[-20:]

    if proc.returncode != 0:
        msg = "\n".join(tail)
        Logger.error(f"{exe.name} failed with exit code {proc.returncode}:\n{msg}")
        raise RuntimeError(
            f"{exe.name} failed with exit code {proc.returncode} in {cwd}:\n{msg}"
        )

    Logger.info(f"{exe.name} finished")
