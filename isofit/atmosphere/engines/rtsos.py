#! /usr/bin/env python3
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

import logging
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, replace
from os.path import abspath, exists, join
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

from isofit import ray
from isofit.atmosphere.atmosphere import BaseAtmosphere
from isofit.core import units
from isofit.core.common import (
    calculate_resample_matrix,
    json_load_ascii,
    load_esd,
    resample_spectrum,
)
from isofit.data import env
from isofit.luts.writer import Writer

Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MieTable:
    """
    Fine and coarse aerosol optics from a GSFC_AC_LUT Mie table.

    Number concentrations are scaled so the total aerosol optical depth at
    ``aot_ref_um`` is 1. Phase matrices have shape (n_wl, n_angle, 6) with
    columns ``phase_matrix_elements``.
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

    def bulk_optics(self) -> dict:
        """
        Combine fine (_f) and coarse (_c) modes.

        Returns ``tau`` (aerosol optical depth per unit AOT at the reference
        wavelength), ``ssa`` and ``phmx`` (scattering-weighted phase matrix).
        """
        ext_f, ext_c = self.n_f * self.cext_f, self.n_c * self.cext_c
        sca_f, sca_c = self.n_f * self.csca_f, self.n_c * self.csca_c
        sca = sca_f + sca_c
        w_f = (sca_f / sca)[:, None, None]
        return {
            "tau": ext_f + ext_c,
            "ssa": sca / (ext_f + ext_c),
            "phmx": w_f * self.phmx_f + (1.0 - w_f) * self.phmx_c,
        }

    @staticmethod
    def concat(tables: list[MieTable]) -> MieTable:
        """
        Merge tables computed for different wavelengths of the same aerosol,
        sorted by wavelength.

        Raises
        ------
        ValueError
            If the tables differ in scattering angles or number concentrations
            (i.e. in the AOT normalization), or share a wavelength.
        """
        first = tables[0]
        for t in tables[1:]:
            if not np.array_equal(t.scat_angle_deg, first.scat_angle_deg):
                raise ValueError("Mie tables have different scattering angles")
            if not np.allclose([t.n_f, t.n_c], [first.n_f, first.n_c], rtol=1e-6):
                raise ValueError(
                    "Mie tables have different number concentrations "
                    "(AOT normalization)"
                )

        wl = np.concatenate([t.wl_nm for t in tables])
        if np.unique(wl).size != wl.size:
            raise ValueError("Mie tables share wavelengths")
        order = np.argsort(wl)

        def cat(name):
            return np.concatenate([getattr(t, name) for t in tables])[order]

        return replace(
            first,
            wl_nm=wl[order],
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
        idx = np.array([np.argmin(np.abs(self.wl_nm - w)) for w in wl_nm])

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


class RtsosRT(BaseAtmosphere, Writer):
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

    # AOD (um) reference wavelength Reference
    aot_ref_um = 0.55

    # Allowed deviation of the Mie-table aerosol optical depth from 1
    aot_ref_tol = 1e-3

    # Atmosphere profile read from <rtsos gas tables>/atmmod/
    profile_files = {
        "ATM_TROPICAL": "afglt.dat",
        "ATM_MIDLAT_SUMMER": "afglms.dat",
        "ATM_MIDLAT_WINTER": "afglmw.dat",
        "ATM_SUBARC_SUMMER": "afglss.dat",
        "ATM_SUBARC_WINTER": "afglsw.dat",
        "ATM_US_STANDARD_1976": "afglus.dat",
    }

    # RTSOS always reads this CH4 profile alongside the selected one
    ch4_profile_file = "afglus_ch4_vmr.dat"

    # Maximum length of the profile path
    max_profile_path = 180

    #: Column order of RTSOS phase matrices (.pmtx files and Mie tables)
    phase_matrix_elements = ("P11", "P22", "P33", "P44", "P12", "P34")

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

    # Detector altitudes closer than this to a profile level reuse that level
    level_tol_km = 1e-6

    # Rayleigh scattering constants (Bodhaine et al. 1999)
    # CO2 in the refractive index and molar mass of air
    rayleigh_co2_ppm = 420.0
    # latitude for gravity
    rayleigh_latitude_deg = 45.0
    # mol-1
    avogadro = 6.02214076e23
    # molecules cm-3 at 288.15 K, 1013.25 hPa
    air_density_ref = 2.546899e19

    def __init__(self, full_config, **kwargs):
        self.config = full_config.forward_model.atmosphere
        self.engine_config = full_config.forward_model.atmosphere.engine
        self.sim_path = self.config.sim_path

        if self.engine_config.gas_mode != "external":
            raise NotImplementedError(
                "RTSOS gas_mode 'layer' is not implemented yet; use 'external'"
            )

        grid = self.engine_config.grid
        self.rt_wl = self.log_grid(grid.start_nm, grid.end_nm, grid.n)

        # RTSOS data locations
        self.gas_dir = Path(
            next(p.path for p in self.engine_config.gas_providers if p.name == "rtsos")
        )

        # Check the aerosol model
        # TODO: more information is needed on aerosol models
        if self.engine_config.aerosol_model > 20:
            raise NotImplementedError(
                "aerosol_model > 20 (dust tables) is not supported; use <= 20"
            )

        super().__init__(full_config, **kwargs)

    def preSim(self):
        """
        One-time setup before the parallel simulations.
        """

        # Parse template file
        self.template = json_load_ascii(self.config.engine.template_file)["MODTRAN"]
        self.modtran_geom = self.template[0]["MODTRANINPUT"]["GEOMETRY"]
        self.modtran_atmos = self.template[0]["MODTRANINPUT"]["ATMOSPHERE"]["M1"]

        # Set atmosphere profile
        # Atmosphere profile for the template's MODTRAN atmosphere (M1)
        atm = self.modtran_atmos.strip().upper()
        if atm not in self.profile_files:
            raise ValueError(
                f"No RTSOS profile for MODTRAN atmosphere {self.atmosphere_type!r}; "
                f"supported: {', '.join(self.profile_files)}"
            )
        self.profile_file = self.profile_files[atm]

        # RTSOS reads <gas_dir>/atmmod/<file> into 180 characters, for the
        # selected profile and the CH4 profile
        atmmod = self.gas_dir / "atmmod"
        longest = max(
            (f"{atmmod}/{name}" for name in (self.profile_file, self.ch4_profile_file)),
            key=len,
        )
        if len(longest) > self.max_profile_path:
            raise ValueError(
                f"RTSOS reads profile paths into {self.max_profile_path} characters; "
                f"{longest} is too long. Use a shorter rtsos gas table path."
            )

        for name in (self.profile_file, self.ch4_profile_file):
            if not (atmmod / name).is_file():
                raise FileNotFoundError(
                    f"RTSOS profile {atmmod / name} not found; "
                    f"check the rtsos gas table path ({self.gas_dir})"
                )

        profile_path = atmmod / self.profile_file
        # Layer boundaries: profile levels plus detector altitudes
        self.layers = self.layer_profile(
            str(profile_path), self.engine_config.sensor_altitude_km
        )

        # Set up preSim working directories
        self.mie_dir = self.sim_path / "mie"
        self.run_dir = self.sim_path / "runs"
        for d in (self.mie_dir, self.run_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.mie = self.build_mie_table(
            aerosol_model=self.engine_config.aerosol_model,
            fmf=self.engine_config.fine_mode_fraction,
            rh=self.engine_config.relative_humidity,
        )
        self.aerosol = self.mie.bulk_optics()

        # Rayleigh optics on the RT grid; phase matrix on the Mie angles
        self.rayleigh_tau = self.rayleigh_layer_tau(
            self.layers, self.rt_wl, self.rayleigh_co2_ppm, self.rayleigh_latitude_deg
        )
        self.rayleigh_depol = self.rayleigh_depolarization(
            self.rayleigh_king_factor(self.rt_wl, self.rayleigh_co2_ppm)
        )
        self.rayleigh_phmx = self.rayleigh_phase_matrix(
            self.mie.scat_angle_deg, self.rayleigh_depol
        )

        # Aerosol vertical distribution: fraction of the column AOD per layer
        self.aerosol_fraction = self.aerosol_layer_fraction(
            self.layers.z_km, self.engine_config.aerosol_scale_height_km
        )

        # Solar irradiance at the sensor bands (uW cm-2 nm-1) like the other
        #    engines (file in mW m-2 nm-1, divided by 10), scaled to the LUT's
        #    day of year (BaseAtmosphere corrects to the scene's day later)
        self.path_solar = self.config.irradiance_file or env.path(
            "data", "oci", "tsis_f0_0p1.txt"
        )
        solar_data = np.loadtxt(self.path_solar)
        wl_solar = solar_data[:, 0].T
        solar_irr = solar_data[:, 1].T

        # Decide units of solar irradiance
        # assuming we want to go to uW/nm/cm2 based on any unit input
        if np.nanmax(solar_irr) > 300.0:
            solar_irr = solar_irr / 10.0
        elif np.nanmax(solar_irr) < 30.0 and np.nanmax(solar_irr) > 3.0:
            solar_irr = solar_irr * 10.0
        elif np.nanmax(solar_irr) < 3.0 and np.nanmax(solar_irr) > 0.3:
            solar_irr = solar_irr * 100.0
        elif np.nanmax(solar_irr) < 300.0 and np.nanmax(solar_irr) > 30.0:
            pass  # range is already within ~ 0-250
        else:
            raise ValueError("Verify units of solar irradiance are in uW/nm/cm2.")

        # apply ESD correction
        self.esd = load_esd()
        # irr_ref = self.esd[200, 1]
        # irr_cur = self.esd[self.dayofyear - 1, 1]
        # solar_irr = solar_irr * irr_ref**2 / irr_cur**2

        # File irradiance is at 1 AU; scale it to the LUT's day of year
        # (BaseAtmosphere corrects to the scene's day later)
        self.esd = load_esd()
        solar_irr = solar_irr / self.esd[self.dayofyear - 1, 1] ** 2

        # stash this for other calcs (in sensor grid)
        self.solar_irr_sensor = resample_spectrum(
            solar_irr, wl_solar, self.wl, self.fwhm
        )

        return {
            "coszen": np.cos(np.radians(self.modtran_geom["PARM2"])),
            "solzen": self.modtran_geom["PARM2"],
            "solar_irr": self.solar_irr_sensor,
        }

    def makeSim(self, point: np.ndarray):
        """Run R0 and R-alpha for one RT run key, if not already done."""
        raise NotImplementedError("RtsosRT.makeSim")

    def readSim(self, point: np.ndarray):
        """Derive LUT quantities for one point, apply gas, band-average."""
        raise NotImplementedError("RtsosRT.readSim: milestone")

    def postSim(self):
        """LUT attributes: conventions, gas provenance, flags."""
        raise NotImplementedError("RtsosRT.postSim: milestone")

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
    def read_mie_table(path: Path) -> MieTable:
        """
        Read a Mie table written by ``rtsos_GSFC_AC_LUT`` (MIE_TABLE_CAL=1).

        Fortran writes PHMXf/PHMXc as (NWV, NANG, 6) in column-major order, so
        h5py returns (6, NANG, NWV); they are transposed back here.
        """
        with h5py.File(path, "r") as f:

            def arr(key):
                return np.asarray(f[key][()], dtype=float)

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

        with h5py.File(tmp, "w") as f:
            f["WV"] = mie.wl_nm / 1000.0
            f["SCAT_ANG"] = mie.scat_angle_deg
            f["CEXTf"], f["CSCATf"] = mie.cext_f, mie.csca_f
            f["CEXTc"], f["CSCATc"] = mie.cext_c, mie.csca_c
            # (n_wl, n_angle, 6) stored as RTSOS does, column-major
            f["PHMXf"] = mie.phmx_f.T
            f["PHMXc"] = mie.phmx_c.T
            f["AerosolNumberConcentration_f"] = [mie.n_f]
            f["AerosolNumberConcentration_c"] = [mie.n_c]
        tmp.replace(path)

    @staticmethod
    def mie_part_complete(part: Path, wl_nm: np.ndarray) -> bool:
        """
        True if ``part`` holds exactly one readable Mie table covering exactly
        ``wl_nm`` (a finished run of the planned wavelength group).
        """
        found = sorted(part.glob("PHMX_*.h5"))
        if len(found) != 1:
            return False
        try:
            mie = RtsosRT.read_mie_table(found[0])
        except (OSError, KeyError):  # damaged or incomplete file
            return False
        return mie.wl_nm.shape == wl_nm.shape and np.allclose(
            mie.wl_nm, wl_nm, rtol=1e-5
        )

    @staticmethod
    def run_rtsos(exe: Path, args: list[str], cwd: Path) -> None:
        """
        Run an RTSOS executable in ``cwd``, sending its output to the ISOFIT log.

        Output lines are logged at DEBUG as they arrive; on failure the last
        lines are logged at ERROR and included in the exception.

        Raises
        ------
        RuntimeError
            If the program exits with a non-zero status.
        """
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

    def write_mie_input(
        self,
        run_dir: Path,
        wl_nm: np.ndarray,
        aerosol_model: int,
        fmf: float,
        rh: float,
    ) -> Path:
        """
        Band file and input file for one GSFC_AC_LUT Mie-table run in ``run_dir``.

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
            self.gsfc_mie_input_template.format(
                n_wl=len(wl_nm),
                aot_ref_um=self.aot_ref_um,
                band_file=band_file.name,
                aux_dir=run_dir,
                gas_dir=self.gas_dir,
                mie_dir=run_dir,
                aerosol_model=aerosol_model,
                fmf=fmf,
                rh=rh,
                profile_file=self.profile_file,
            )
        )
        return inp

    def build_mie_table(
        self,
        aerosol_model: int,
        fmf: float,
        rh: float,
    ) -> MieTable:
        """
        Use rtsos_GSFC_AC_LUT to build the mie table and aerosol optical properties.

        The table covers ``rt_wl`` plus the AOD reference wavelength, so the
        normalization (total-column extinction = 1 at ``aot_ref_um``, ISOFIT's
        AOT550 definition) can be checked.

        The table is computed in parallel and stitched together. If a run stops
        mid-execution, the parts can be picked up and completed. Partial tables
        will be deleted after stitching and completion.

        TODO: Check the behavior of passing in a prebuilt mie_table.h5

        TODO: Depending on the aerosol model, fine and coarse fractions cannot
        be cleanly separated; the workaround here needs to be checked.
        """
        ref_nm = units.micron_to_nm(self.aot_ref_um)
        mie_wl = np.unique(np.append(self.rt_wl, ref_nm))

        model_dir = self.mie_dir / f"model{aerosol_model}_fmf{fmf:.2f}_rh{rh:.2f}"
        table = model_dir / self.mie_table_file  # this run's table; always written here
        source = self.engine_config.mie_table_file  # optional starting point; only read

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
                        self.write_mie_input(part, wl, aerosol_model, fmf, rh)
                    )

            Logger.info(
                f"Building Mie table for {missing.size} of {mie_wl.size} "
                f"wavelengths on {n_parts} cores"
            )
            if inputs:
                runner = ray.put(self.run_rtsos)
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

        return mie.select(self.rt_wl)

    @staticmethod
    def layer_profile(
        profile_path: str, detector_km: list[float] | None
    ) -> AtmosphereProfile:
        """
        Profile levels that bound the RT layers: the profile's levels plus every
        detector altitude, since RTSOS detectors must sit on layer boundaries.
        Surface and TOA (the profile's bottom and top) are always boundaries.
        """

        # Load profile file
        data = np.loadtxt(profile_path, skiprows=2, comments="#", usecols=range(9))
        profile = AtmosphereProfile(*data[np.argsort(data[:, 0])].T)

        z = profile.z_km
        new = np.unique(np.asarray(detector_km or [], dtype=float))
        if new.size and (new.min() <= z[0] or new.max() >= z[-1]):
            raise ValueError(
                f"Detector altitudes must lie inside the profile ({z[0]:g}, "
                f"{z[-1]:g}) km (surface and TOA are always detectors); "
            )
        on_level = np.isclose(
            new[:, None], z[None, :], rtol=0.0, atol=RtsosRT.level_tol_km
        ).any(axis=1)
        new = new[~on_level]

        if not new.size:
            return profile

        z_all = np.sort(np.concatenate([z, new]))

        # Interpolate pressure (log-linear)
        p = np.exp(np.interp(z_all, z, np.log(profile.p_mb)))

        # Interpolate temperature (linear)
        t = np.interp(z_all, z, profile.t_k)

        # Interpolate air density (log-linear)
        n_air = np.exp(np.interp(z_all, z, np.log(profile.n_air)))

        # Interpolate mixing ratios (linear)
        gases = {
            name: np.interp(z_all, z, getattr(profile, name) / profile.n_air) * n_air
            for name in ("n_o3", "n_o2", "n_h2o", "n_co2", "n_no2")
        }
        return AtmosphereProfile(z_km=z_all, p_mb=p, t_k=t, n_air=n_air, **gases)

    @staticmethod
    def rayleigh_king_factor(wl_nm: np.ndarray, co2_ppm: float) -> np.ndarray:
        """
        King factor of air (Bodhaine et al. 1999): N2 and O2 from Bates (1984),
        Ar 1.00, CO2 1.15, weighted by volume.
        """
        w2 = (np.asarray(wl_nm, dtype=float) / 1000.0) ** -2  # um-2
        f_n2 = 1.034 + 3.17e-4 * w2
        f_o2 = 1.096 + 1.385e-3 * w2 + 1.448e-4 * w2**2
        co2 = co2_ppm * 1e-4  # percent by volume
        return (78.084 * f_n2 + 20.946 * f_o2 + 0.934 * 1.00 + co2 * 1.15) / (
            78.084 + 20.946 + 0.934 + co2
        )

    @staticmethod
    def rayleigh_cross_section(wl_nm: np.ndarray, co2_ppm: float) -> np.ndarray:
        """
        Rayleigh scattering cross section of air per molecule (cm2), Bodhaine
        et al. (1999): refractive index of air with 300 ppm CO2 (Peck & Reeder
        1972), scaled to ``co2_ppm``, and the King factor.
        """
        wl_um = np.asarray(wl_nm, dtype=float) / 1000.0
        s2 = wl_um**-2
        n300 = 1.0 + 1e-8 * (
            8060.51 + 2480990.0 / (132.274 - s2) + 17455.7 / (39.32957 - s2)
        )
        n = 1.0 + (n300 - 1.0) * (1.0 + 0.54 * (co2_ppm * 1e-6 - 0.0003))
        wl_cm = wl_um * 1e-4
        return (
            24.0
            * np.pi**3
            * (n**2 - 1.0) ** 2
            / (wl_cm**4 * RtsosRT.air_density_ref**2 * (n**2 + 2.0) ** 2)
            * RtsosRT.rayleigh_king_factor(wl_nm, co2_ppm)
        )

    @staticmethod
    def gravity(z_km: np.ndarray, latitude_deg: float) -> np.ndarray:
        """
        Gravity (cm s-2) at altitude and latitude, as in Bodhaine et al. (1999).
        The formula takes altitude in metres.
        """
        c2 = np.cos(np.radians(2.0 * latitude_deg))
        g0 = 980.6160 * (1.0 - 0.0026373 * c2 + 0.0000059 * c2**2)
        z = np.asarray(z_km, dtype=float) * 1e3  # m
        return (
            g0
            - (3.085462e-4 + 2.27e-7 * c2) * z
            + (7.254e-11 + 1.0e-13 * c2) * z**2
            - (1.517e-17 + 6e-20 * c2) * z**3
        )

    @staticmethod
    def rayleigh_layer_tau(
        layers: AtmosphereProfile,
        wl_nm: np.ndarray,
        co2_ppm: float,
        latitude_deg: float,
    ) -> np.ndarray:
        """
        Rayleigh optical depth per layer, shape (n_layer, n_wl), layers from the
        surface up: cross section times the hydrostatic air column of each layer,
        N_A dp / (m_air g), with g at the layer's mid-altitude.
        """
        m_air = 15.0556 * co2_ppm * 1e-6 + 28.9595  # g mol-1
        dp = -np.diff(layers.p_mb) * 1e3  # dyn cm-2
        z_mid = 0.5 * (layers.z_km[:-1] + layers.z_km[1:])
        column = dp * RtsosRT.avogadro / (m_air * RtsosRT.gravity(z_mid, latitude_deg))
        sigma = RtsosRT.rayleigh_cross_section(wl_nm, co2_ppm)
        return column[:, None] * sigma[None, :]

    @staticmethod
    def rayleigh_depolarization(king: np.ndarray) -> np.ndarray:
        """Depolarization factor from the King factor: 6(F - 1) / (3 + 7F)."""
        king = np.asarray(king, dtype=float)
        return (6.0 * king - 6.0) / (3.0 + 7.0 * king)

    @staticmethod
    def rayleigh_phase_matrix(angle_deg: np.ndarray, depol: np.ndarray) -> np.ndarray:
        """
        Rayleigh phase matrix with depolarization (Hansen & Travis 1974), shape
        (n_wl, n_angle, 6) in ``phase_matrix_elements`` order. P11 averages to 1
        over the sphere; P12 is negative (same convention as the Mie tables).
        """
        mu = np.cos(np.radians(angle_deg))[None, :]
        d = np.asarray(depol, dtype=float)[:, None]
        delta = (1.0 - d) / (1.0 + d / 2.0)
        delta_p = (1.0 - 2.0 * d) / (1.0 - d)
        p11 = delta * 0.75 * (1.0 + mu**2) + (1.0 - delta)
        p22 = delta * 0.75 * (1.0 + mu**2)
        p33 = delta * 1.5 * mu
        p44 = delta * delta_p * 1.5 * mu
        p12 = -delta * 0.75 * (1.0 - mu**2)
        p34 = np.zeros_like(p11)
        return np.stack([p11, p22, p33, p44, p12, p34], axis=-1)

    @staticmethod
    def aerosol_layer_fraction(z_km: np.ndarray, scale_height_km: float) -> np.ndarray:
        """
        Fraction of the column aerosol optical depth in each layer (surface up)
        for an exponential profile with scale height H, measured from the
        surface (the lowest boundary):
        f_l = exp(-(z_l - z_0)/H) - exp(-(z_{l+1} - z_0)/H), normalized to sum to 1
        so the layers add up to exactly the column AOD.

        Raises
        ------
        ValueError
            If the scale height is not positive.
        """
        if scale_height_km <= 0:
            raise ValueError(
                f"aerosol scale height must be > 0 km, got {scale_height_km}"
            )
        z = np.asarray(z_km, dtype=float)
        e = np.exp(-(z - z[0]) / scale_height_km)
        fraction = e[:-1] - e[1:]
        return fraction / fraction.sum()


@ray.remote(num_cpus=1)
def run_mie_part(runner, exe, inp: Path) -> Path:
    """
    One rtsos_GSFC_AC_LUT Mie-table run (one wavelength group), in the folder
    holding its input file. Returns that folder.
    """
    runner(exe, [inp.name], inp.parent)
    return inp.parent
