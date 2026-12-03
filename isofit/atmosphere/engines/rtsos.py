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
import os
import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np

from isofit import ray
from isofit.atmosphere.atmosphere import BaseAtmosphere
from isofit.core import units
from isofit.core.common import json_load_ascii, load_esd, resample_spectrum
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


class AerosolOpticalProperties:
    """
    Mixin: aerosol optics from Mie tables built with ``rtsos_GSFC_AC_LUT``
    (parallel, resumable, growing; D16, D17). No ``__init__``; constants are
    class attributes. ``build_mie_table`` needs ``n_cores`` on the host.
    """

    # AOD reference wavelength (um)
    aot_ref_um = 0.55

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
    ) -> MieTable:
        """
        Use rtsos_GSFC_AC_LUT to build the mie table and aerosol optical properties.

        The table covers ``wl_nm`` plus the AOD reference wavelength, so the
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
        mie_wl = np.unique(np.append(wl_nm, ref_nm))

        model_dir = mie_dir / f"model{aerosol_model}_fmf{fmf:.2f}_rh{rh:.2f}"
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
                runner = ray.put(run_rtsos)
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

        return mie.select(wl_nm)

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
        w2 = units.nm_to_micron(wl_nm) ** -2

        # Bodhaine et al. (1999) Eq. (5)
        f_n2 = 1.034 + 3.17e-4 * w2

        # Bodhaine et al. (1999) Eq. (6)
        f_o2 = 1.096 + 1.385e-3 * w2 + 1.448e-4 * w2**2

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
        w2 = wl_um**-2

        # Peck and Reeder's (1972) formula
        # for the refractive index of dry air with 300 ppm CO2 concentration
        # Bodhaine et al. (1999) Eq. (18)
        n300 = 1.0 + 1e-8 * (
            8060.51 + 2480990.0 / (132.274 - w2) + 17455.7 / (39.32957 - w2)
        )
        # Bodhaine et al. (1999) Eq. (19)
        n = 1.0 + (n300 - 1.0) * (1.0 + 0.54 * (cls.rayleigh_co2_ppm * 1e-6 - 0.0003))
        wl_cm = wl_um * 1e-4

        # Bodhaine et al. (1999) Eq. (22)
        return (
            24.0
            * np.pi**3
            * (n**2 - 1.0) ** 2
            / (wl_cm**4 * cls.air_density_ref**2 * (n**2 + 2.0) ** 2)
            * cls.rayleigh_king_factor(wl_nm)
        )

    @staticmethod
    def gravity(z_km: np.ndarray, latitude_deg: float) -> np.ndarray:
        """
        Gravity (cm s-2) at altitude and latitude, as in Bodhaine et al. (1999).
        The formula takes altitude in metres.
        """
        c2 = np.cos(np.radians(2.0 * latitude_deg))

        # Bodhaine et al. (1999) Eq. (11)
        g0 = 980.6160 * (1.0 - 0.0026373 * c2 + 0.0000059 * c2**2)
        z = np.asarray(z_km, dtype=float) * 1e3  # m

        # Bodhaine et al. (1999) Eq. (10)
        return (
            g0
            - (3.085462e-4 + 2.27e-7 * c2) * z
            + (7.254e-11 + 1.0e-13 * c2) * z**2
            - (1.517e-17 + 6e-20 * c2) * z**3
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


class SoSRunner:
    """
    Mixin: input files for and output of ``rtsos_rao_dg`` (one monochromatic
    run). No ``__init__``; constants are class attributes.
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

    # A run whose checks exceed this is logged as inconsistent (relative
    # azimuth spread of the upward transmittance, |U|/I of the surface term,
    # negative diffuse terms, S outside [0, 1])
    run_check_tol = 1e-3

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

        for name, a in (("solar zenith", sza), ("view zenith", vza)):
            if not a.size or np.any((a < 0) | (a >= 90)):
                raise ValueError(
                    f"{name} angles must lie in [0, 90) deg, got {a.tolist()}"
                )
        if not phi.size or np.any((phi < 0) | (phi > 360)):
            raise ValueError(f"azimuths must lie in [0, 360] deg, got {phi.tolist()}")

        lines = [f"{sza.size}"]
        lines += [f"{180.0 - a:.6f}" for a in sza]
        lines += [f"{vza.size} {phi.size}"]
        lines += [f"{a:.6f}" for a in vza]
        lines += [f"{a:.6f}" for a in phi]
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
        z = np.asarray(layers.z_km, dtype=float)
        n_layer = z.size - 1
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

        # Detector levels (index into z): surface, requested, TOA
        det = {0, n_layer}
        for alt in detector_km or []:
            hit = np.flatnonzero(np.isclose(z, alt, rtol=0.0, atol=cls.level_tol_km))
            if hit.size != 1:
                raise ValueError(f"detector at {alt} km is not a layer boundary")
            det.add(int(hit[0]))

        names = []
        for f in pmtx_files:
            name = os.path.relpath(f, folder)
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
            if level in det:
                records.append(detector)
            if level > 0:
                i = level - 1  # layer between levels level-1 and level
                t_mean = 0.5 * (layers.t_k[i] + layers.t_k[i + 1])
                records.append(
                    f"{level} {tau[i]:.10e} {ssa[i]:.12f} {wl_um:.6f} "
                    f"{t_mean:.3f} 0 {z[i + 1] - z[0]:.6f}"
                )
        records.append(f"-200 {albedo:.10f} 1.0 1.5 0 0 0")
        records.append(f"{numerics.ncol} {numerics.nquad_a} {numerics.nquad_o}")
        records.append(f"{n_layer} {numerics.maxlord} {numerics.maxmord}")
        records += names

        (folder / cls.sosi_input_file).write_text("\n".join(records) + "\n")
        return z[sorted(det, reverse=True)]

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

        mu0, e_down, e_up, rows = [], [], [], []
        lines = Path(path).read_text().splitlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith("SOLAR MU0="):
                mu0.append(float(line.split("=")[1]))
                e_down.append(float(lines[i + 1].split("=")[1]))
                e_up.append(float(lines[i + 2].split("=")[1]))
                block = []
                for row in lines[i + 4 : i + 4 + n_row]:
                    block.append([float(v) for v in re.findall(number, row, re.I)])
                rows.append(np.array(block))
                i += 4 + n_row
            else:
                i += 1

        n_block = len(mu0)
        if n_block == 0 or n_block % n_sun:
            raise ValueError(
                f"{path}: {n_block} sun-angle blocks, expected a multiple of {n_sun}"
            )
        if any(b.shape != (n_row, 6) for b in rows):
            raise ValueError(f"{path}: expected {n_row} rows of 6 values per block")

        n_det = n_block // n_sun
        data = np.array(rows).reshape(n_det, n_sun, phi.size, vza.size, 6)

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
        if not all(np.all(np.isfinite(a)) for a in (out.e_down, out.e_up, out.stokes)):
            raise ValueError(f"{path}: non-finite values in the RTSOS output")

        return out

    @classmethod
    def run_rt(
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
        check: bool = True,
    ) -> Path:
        """
        monochromatic runs for R0 (0 albedo) and RA (alpha albedo).
        Shared phase matrix (.pmtx) files.
        Will pack the two albedos in respective folders.
        Will skip if result already exists.

        Azimuths are in the RTSOS convention. ``attrs`` (provenance) is stored
        with the result.

        TODO: Check the folder structure. Iterate if it's not great.

        Returns
        -------
        Path
            ``result``
        """
        if result.is_file():
            return result

        sza = np.atleast_1d(np.asarray(solar_zenith_deg, dtype=float))

        # Write the phase matrix file
        pmtx = cls.write_layer_pmtx(folder / "pmtx", angle_deg, optics)

        # Loop through two albedos (black surface, albedo surface)
        outputs = {}
        for name, alb, sun in (("r0", 0.0, sza), ("ra", albedo, sza[:1])):
            run = folder / name
            run.mkdir(parents=True, exist_ok=True)

            # Write the primary monochromatic rtsos input files
            det = cls.write_sosi_dat(
                run, optics, layers, wl_nm, detector_km, alb, numerics, pmtx
            )
            # Write the angle file for the rtsos run
            cls.write_sosi_amu(run, sun, view_zenith_deg, azimuth_deg)

            run_rtsos(exe, [cls.sosi_input_file, cls.sos_output_file], run)

            outputs[name] = cls.read_sos_output(
                run / cls.sos_output_file, sun.size, view_zenith_deg, azimuth_deg
            )

        # Optical depth from the surface to each level, and at each detector
        z = np.asarray(layers.z_km, dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(optics.tau)])
        levels = [int(np.argmin(np.abs(z - d))) for d in det]

        # Optional checks against heuristic run content
        if check:
            checks = cls.check_run(
                outputs["r0"],
                outputs["ra"],
                albedo,
                cum[-1],
                cum[levels],
                view_zenith_deg,
            )
            for msg in checks:
                Logger.warning(f"{result}: {msg}")

        # Write to partial file for interrupted builds
        tmp = result.with_name(result.name + ".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs.update(
                {"wl_nm": wl_nm, "albedo": albedo, "ra_sun_index": 0, **(attrs or {})}
            )
            f["solar_zenith_deg"] = sza
            f["view_zenith_deg"] = np.asarray(view_zenith_deg, dtype=float)
            f["azimuth_deg"] = np.asarray(azimuth_deg, dtype=float)
            f["detector_km"] = det
            f["layer_tau"] = optics.tau
            f["tau_below_detector"] = cum[levels]
            for name, out in outputs.items():
                for key in ("mu0", "e_down", "e_up", "stokes"):
                    f[f"{name}/{key}"] = getattr(out, key)

        tmp.replace(result)

        if not keep_raw:
            shutil.rmtree(folder, ignore_errors=True)

        return result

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
        Consistency of one R0/R-alpha pair, before any guard (D29): spherical
        albedo in [0, 1], upward transmittance independent of azimuth, surface
        term unpolarized in U, transmittances <= 1, diffuse terms >= 0.
        Returns messages for the checks that exceed ``run_check_tol``.
        """
        tol = cls.run_check_tol
        msgs = []
        # Cosine of solar zenith angle
        mu_s = r0.mu0

        # Downward irradiance at surface
        e0, ea = r0.e_down[-1], ra.e_down[-1, 0]

        # No light at the surface
        if ea <= np.finfo(float).eps:
            return msgs

        sphalb = (1.0 - e0[0] / ea) / albedo
        if not -tol <= sphalb <= 1.0 + tol:
            msgs.append(f"spherical albedo {sphalb:.4g} outside [0, 1]")

        surface = (ra.stokes[:, 0] - r0.stokes[:, 0]) / (albedo * ea / np.pi)
        i = surface[..., 0]
        mean = i.mean(axis=-1)
        lit = mean > tol
        if lit.any():
            # Check the lambertion assumption
            spread = ((i.max(axis=-1) - i.min(axis=-1))[lit] / mean[lit]).max()
            if spread > tol:
                msgs.append(f"upward transmittance varies by {spread:.2g} over azimuth")
            u = (np.abs(surface[..., 2]).max(axis=-1)[lit] / mean[lit]).max()
            if u > tol:
                msgs.append(f"surface term has |U|/I up to {u:.2g}")

        t_down = e0 / (np.pi * mu_s)
        if np.any(t_down > 1.2 + tol):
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
        One run key's results (written by ``run_rt``): the ``wl*.h5`` files in
        ``folder`` stacked over wavelength into the arrays readSim uses
        (shapes: w wavelengths, d detectors, s sun angles, v views, a azimuths).

        Raises
        ------
        FileNotFoundError
            If ``folder`` does not hold exactly ``n_wl`` wavelength files.
        ValueError
            If the files disagree in geometry or R-alpha settings.
        """
        files = sorted(folder.glob("wl*.h5"))
        if len(files) != n_wl:
            raise FileNotFoundError(
                f"{folder}: {len(files)} of {n_wl} wavelength files"
            )

        parts = []
        for path in files:
            with h5py.File(path, "r") as f:
                parts.append(
                    {
                        "wl_nm": float(f.attrs["wl_nm"]),
                        "albedo": float(f.attrs["albedo"]),
                        "ra_sun_index": int(f.attrs["ra_sun_index"]),
                        "geometry": [
                            f[k][()]
                            for k in (
                                "solar_zenith_deg",
                                "view_zenith_deg",
                                "azimuth_deg",
                                "detector_km",
                            )
                        ],
                        "mu0": f["r0/mu0"][()],
                        "r0_stokes": f["r0/stokes"][()],
                        "r0_e_down": f["r0/e_down"][()],
                        "ra_stokes": f["ra/stokes"][()],
                        "ra_e_down": f["ra/e_down"][()],
                        "tau_column": float(f["layer_tau"][()].sum()),
                        "tau_below_detector": f["tau_below_detector"][()],
                    }
                )
        parts.sort(key=lambda p: p["wl_nm"])

        first = parts[0]
        for p in parts[1:]:
            same = all(
                np.array_equal(a, b) for a, b in zip(p["geometry"], first["geometry"])
            )
            if not (
                same
                and p["albedo"] == first["albedo"]
                and p["ra_sun_index"] == first["ra_sun_index"]
            ):
                raise ValueError(
                    f"{folder}: wavelength files differ in geometry or R-alpha"
                )

        stack = lambda key: np.stack([p[key] for p in parts])  # noqa: E731
        sza, vza, phi, det = first["geometry"]
        return {
            "wl_nm": stack("wl_nm"),
            "mu0": first["mu0"],
            "solar_zenith_deg": sza,
            "view_zenith_deg": vza,
            "azimuth_deg": phi,
            "detector_km": det,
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
        t = np.radians(np.asarray(angle_deg, dtype=float))
        p = np.asarray(p11, dtype=float)
        ta, tb = t[:-1], t[1:]
        pa, pb = p[..., :-1], p[..., 1:]
        h = tb - ta
        # integral of sin(t) and of (t - ta) sin(t) over [ta, tb]
        s0 = np.cos(ta) - np.cos(tb)
        s1 = np.sin(tb) - np.sin(ta) - h * np.cos(tb)
        return 0.5 * np.sum(pa * s0 + (pb - pa) / h * s1, axis=-1)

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
        header = "<  " + "  ".join("F" + e[1:] for e in cls.phase_matrix_elements)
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

    # RTSOS always reads this CH4 profile alongside the selected one
    ch4_profile_file = "afglus_ch4_vmr.dat"

    # Conventions of the stored LUT, written to its "rtsos_conventions"
    # attribute (JSON) by postSim. Verified against rtsos_rao_dg by V4-V5.
    lut_conventions = {
        "reflectance": (
            "rhoatm, rhoatm_Q, rhoatm_U = pi * L / (mu_s * E0); L the path "
            "radiance (black surface), E0 the solar irradiance at the top of the "
            "atmosphere normal to the beam, mu_s = cos(solar_zenith)"
        ),
        "transmittances": (
            "dimensionless. transm_down_*: sun to surface (full column). "
            "transm_up_*: surface to sensor, radiance at the sensor per unit "
            "isotropic surface-leaving radiance. sphalb: spherical albedo of the "
            "full column. Surface model: L = rhoatm + T_down T_up rho (mu_s E0 / pi) "
            "/ (1 - sphalb rho)"
        ),
        "transm_up_Q": (
            "Q at the sensor per unit unpolarized isotropic surface-leaving "
            "radiance (polarization the surface term acquires on the way up), in "
            "the Stokes frame below; its U is zero by symmetry"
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
        "aot550": "aerosol optical depth at 550 nm, total column",
        "wavelength": "nm",
    }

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
                f"No RTSOS profile for MODTRAN atmosphere {atm!r}; "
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
        if len(longest) > self.max_path_length:
            raise ValueError(
                f"RTSOS reads profile paths into {self.max_path_length} characters; "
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
            self.gas_dir,
            self.profile_file,
            self.mie_dir,
            self.engine_config.mie_table_file,
            self.rt_wl,
            aerosol_model=self.engine_config.aerosol_model,
            fmf=self.engine_config.fine_mode_fraction,
            rh=self.engine_config.relative_humidity,
        )
        self.aerosol = self.mie.bulk_optics()

        # Rayleigh optics on the RT grid; phase matrix on the Mie angles
        self.rayleigh_tau = self.rayleigh_layer_tau(self.layers, self.rt_wl)
        self.rayleigh_depol = self.rayleigh_depolarization(
            self.rayleigh_king_factor(self.rt_wl)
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

    def readSim(self, point: np.ndarray) -> dict:
        """
        LUT quantities for one point, from its run's parsed R0 and R-alpha
        output (all RT wavelengths). RTSOS normalizes the sun to irradiance pi,
        so reflectance is radiance / mu_s.

        """
        run = self.read_run(self.run_dir / self.run_key(point), self.rt_wl.size)
        det, sun, view, az = self.geometry_index(point)

        # Cosine of the solar zenith angle
        mu_s = run["mu0"][sun]

        # Cosine of the view zenith angle
        mu_v = np.cos(np.radians(run["view_zenith_deg"][view]))
        k = run["ra_sun_index"]
        albedo = run["albedo"]
        # surface detector, last in file order
        surf = -1

        # (w, d, s, v, a, 4)
        # w - wavelength
        # d - detector
        # s - solar zenith angle
        # v - view zenith angle
        # a - azimuth
        # 4 - Stokes

        # 0 albedo run
        r0 = run["r0_stokes"]

        # w/ albedo run
        ra = run["ra_stokes"]

        # Path reflectance (black surface)
        path = r0[:, det, sun, view, az] / mu_s

        # Sun to surface
        e0 = run["r0_e_down"][:, surf]
        down_dir = np.exp(-run["tau_column"] / mu_s)
        down_dif = np.maximum(e0[:, sun] / (np.pi * mu_s) - down_dir, 0.0)

        # Spherical albedo; 0 where no light reaches the surface
        ea = run["ra_e_down"][:, surf, 0]
        lit = ea > np.finfo(float).eps
        safe_ea = np.where(lit, ea, 1.0)
        sphalb = np.clip(
            np.where(lit, (1.0 - e0[:, k] / safe_ea) / albedo, 0.0), 0.0, 1.0
        )

        # Surface to detector, per unit surface radiance, averaged over azimuth;
        # direct only where no light reaches the surface
        up_dir = np.exp(-run["tau_below_detector"][:, det] / mu_v)
        surface = (ra[:, det, 0, view] - r0[:, det, k, view]) / (
            albedo * safe_ea / np.pi
        )[:, None, None]
        up_total = np.where(lit, surface[..., 0].mean(axis=-1), up_dir)
        up_q = np.where(lit, surface[..., 1].mean(axis=-1), 0.0)

        return {
            "wl": run["wl_nm"],
            "rhoatm": path[:, 0],
            "rhoatm_Q": path[:, 1],
            "rhoatm_U": path[:, 2],
            "transm_down_dir": down_dir,
            "transm_down_dif": down_dif,
            "transm_up_dir": up_dir,
            "transm_up_dif": np.maximum(up_total - up_dir, 0.0),
            "transm_up_Q": up_q,
            "sphalb": sphalb,
        }

    def postSim(self):
        """
        LUT attributes: conventions (``lut_conventions``) as JSON in
        ``rtsos_conventions``. Provenance follows with step 6.
        """
        self.lut.setAttr(
            "rtsos_conventions", json.dumps(self.lut_conventions, indent=1)
        )

    @staticmethod
    def log_grid(start_nm: float, end_nm: float, n: int) -> np.ndarray:
        """
        Wavelengths evenly spaced in ln(wavelength), endpoints included.
        """
        return np.exp(np.linspace(np.log(start_nm), np.log(end_nm), n))

    @classmethod
    def layer_profile(
        cls, profile_path: str, detector_km: list[float] | None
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
                f"got {new.tolist()}"
            )
        on_level = np.isclose(
            new[:, None], z[None, :], rtol=0.0, atol=cls.level_tol_km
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

    @staticmethod
    def mix_layer_optics(
        aot550: float,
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

        tau_a = AOT550 * tau_mie * f_l;  tau = tau_R + tau_a (+ tau_g)
        ssa = (tau_R + ssa_a tau_a) / tau
        F = (tau_R F_R + ssa_a tau_a F_a) / (tau_R + ssa_a tau_a)

        Valid as is because the Mie and Rayleigh matrices share the normalization
        (1/2 integral of P11 over cos = 1) and the P12 sign.

        Parameters
        ----------
        aot550 : float
            Column aerosol optical depth at ``aot_ref_um``.
        rayleigh_tau : np.ndarray
            Rayleigh optical depth per layer (n_layer).
        rayleigh_phmx, aerosol_phmx : np.ndarray
            Phase matrices on the Mie angle grid (n_angle, 6).
        aerosol_tau, aerosol_ssa : float
            Bulk aerosol optical depth per unit AOT550, and its single-scattering
            albedo (``MieTable.bulk_optics`` at this wavelength).
        aerosol_fraction : np.ndarray
            Fraction of the column AOD per layer (n_layer).
        gas_tau : np.ndarray, optional
            Gas absorption optical depth per layer (n_layer); Option A only.

        Raises
        ------
        ValueError
            If AOT550 < 0, a layer has no Rayleigh optical depth, or the
            per-layer arrays differ in shape.
        """
        tau_r = np.asarray(rayleigh_tau, dtype=float)
        frac = np.asarray(aerosol_fraction, dtype=float)
        if aot550 < 0:
            raise ValueError(f"AOT550 must be >= 0, got {aot550}")
        if frac.shape != tau_r.shape:
            raise ValueError(
                f"aerosol_fraction has shape {frac.shape}, rayleigh_tau {tau_r.shape}"
            )
        if np.any(tau_r <= 0):
            raise ValueError("Rayleigh optical depth must be > 0 in every layer")

        tau_a = aot550 * float(aerosol_tau) * frac
        sca = tau_r + float(aerosol_ssa) * tau_a
        tau = tau_r + tau_a
        if gas_tau is not None:
            gas_tau = np.asarray(gas_tau, dtype=float)
            if gas_tau.shape != tau_r.shape:
                raise ValueError(
                    f"gas_tau has shape {gas_tau.shape}, rayleigh_tau {tau_r.shape}"
                )
            tau = tau + gas_tau

        w_r = (tau_r / sca)[:, None, None]
        phmx = (
            w_r * np.asarray(rayleigh_phmx)[None]
            + (1.0 - w_r) * np.asarray(aerosol_phmx)[None]
        )
        return LayerOptics(tau=tau, ssa=sca / tau, phmx=phmx)


@ray.remote(num_cpus=1)
def run_mie_part(runner, exe: Path, inp: Path) -> Path:
    """
    One rtsos_GSFC_AC_LUT Mie-table run (one wavelength group), in the folder
    holding its input file. Returns that folder.
    """
    runner(exe, [inp.name], inp.parent)
    return inp.parent


@ray.remote(num_cpus=1, memory=1e9)
def run_rt_task(**kwargs) -> Path:
    """
    One RT-stage task: R0 and R-alpha for one (run key, wavelength)
    (``RtsosRT.run_rt``). One rtsos_rao_dg process needs ~0.93 GB.
    """
    return RtsosRT.run_rt(**kwargs)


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
