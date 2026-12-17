"""
RTSOS engine configuration.

RTSOS: vector successive orders of scattering radiative transfer
(https://github.com/aoog-umbc/rtsos). ISOFIT runs the stock RTSOS executables
gas-free and applies gas absorption as a separate transmittance.
"""

from typing import Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    DirectoryPath,
    Field,
    FilePath,
    field_validator,
    model_validator,
)

from isofit.configs.base import SectionModel

from . import standardName

# Relative humidities of RTSOS's aerosol tables (models 1-20)
RTSOS_TABLE_RH = (0.30, 0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


class RtsosNumerics(BaseModel):
    """
    Numerical settings passed to ``rtsos_rao_dg`` (``sosi.dat``).
    """

    model_config = ConfigDict(extra="forbid")

    ncol: int = Field(
        gt=0,
        description="Maximum number of scattering orders (NCOL)",
        examples=[40],
    )

    nquad_a: int = Field(
        gt=0,
        description="Number of quadrature points in the atmosphere (NQUADA)",
        examples=[48],
    )

    nquad_o: int = Field(
        gt=0,
        description="Number of quadrature points in the ocean (NQUADO)",
        examples=[48],
    )

    maxlord: int = Field(
        gt=0,
        description="Maximum Legendre expansion order of the phase matrices (MAXLORD)",
        examples=[48],
    )

    maxmord: int = Field(
        gt=0,
        description="Maximum Fourier (azimuth) order (MAXMORD)",
        examples=[30],
    )


class RtsosGrid(BaseModel):
    """
    Monochromatic RT wavelength grid, evenly spaced in ln(wavelength).
    """

    model_config = ConfigDict(extra="forbid")

    start_nm: float = Field(
        gt=0,
        description="First RT wavelength (nm)",
        examples=[350.0],
    )

    end_nm: float = Field(
        gt=0,
        description="Last RT wavelength (nm)",
        examples=[2500.0],
    )

    n: int = Field(
        gt=1,
        description="Number of wavelengths, endpoints included",
        examples=[29],
    )

    @model_validator(mode="after")
    def check_range(self):
        if self.end_nm <= self.start_nm:
            raise ValueError(
                f"grid: end_nm ({self.end_nm}) must be greater than start_nm ({self.start_nm})"
            )
        return self


class RtsosConfig(SectionModel):
    """
    RTSOS engine configuration.

    Builds polarized atmospheric LUTs for a Lambertian surface,
    at TOA or airborne sensor altitudes.

    Examples
    --------
    >>> from isofit.configs.sections.atmosphere.engines import RtsosConfig
    >>> rtsos = RtsosConfig(base="rtsos")
    >>> rtsos.name, rtsos.grid.n
    ('rtsos', 29)
    """

    section = "forward_model.atmosphere.engine"
    defaults = "rtsos"

    model_config = ConfigDict(extra="forbid")

    name: Annotated[Literal["rtsos"], BeforeValidator(standardName)] = Field(
        description='Engine identifier. Must be ``"rtsos"``',
    )

    base_dir: Optional[DirectoryPath] = Field(
        description=(
            "Directory containing the RTSOS executables. The base config defaults "
            "this to the ISOFIT ini ``rtsos`` path; if null, executables are found on PATH"
        ),
        examples=["/opt/rtsos/bin"],
    )

    data_dir: str = Field(
        description=(
            "RTSOS's gas data directory (Gas_Absorption_Coefficients): atmosphere "
            "profiles and the CH4 profile in atmmod/, the O3 and NO2 cross "
            "sections; also passed to rtsos_GSFC_AC_LUT"
        ),
        examples=["/opt/isofit/data/rtsos_aux_files/Gas_Absorption_Coefficients"],
    )

    gas_file: str = Field(
        description=(
            "Gas absorption file (Zarr store, schema 1.0) with the line, "
            "water-vapour continuum and O2 collision-induced absorption"
        ),
        examples=["/opt/isofit/data/rtsos_aux_files/gas_absorption_v1.zarr"],
    )

    grid: RtsosGrid = Field(
        description="Monochromatic RT wavelength grid",
    )

    aerosol_model: int = Field(
        description="RTSOS built-in aerosol model index (IAEROSOL): -1 or 1-20 (dust models 21-30 not supported)",
        examples=[-1],
    )

    fine_mode_fraction: float = Field(
        ge=0,
        le=1,
        description=(
            "Fine-mode volume fraction (RTSOS AeroFMF). Used only with "
            "aerosol_model -1; models 1-20 use their own value"
        ),
        examples=[0.5],
    )

    relative_humidity: float = Field(
        ge=0,
        lt=1,
        description=(
            "Relative humidity used for aerosol hygroscopic growth (0-1). "
            "Models 1-20 take one of RTSOS's table values: "
            + ", ".join(f"{rh:.2f}" for rh in RTSOS_TABLE_RH)
        ),
        examples=[0.8],
    )

    aerosol_scale_height_km: float = Field(
        gt=0,
        description="Scale height of the exponential aerosol vertical profile (km)",
        examples=[2.0],
    )

    albedo_alpha: float = Field(
        gt=0,
        le=1,
        description="Lambertian albedo of the second RT run used for upward transmittance and sphalb",
        examples=[0.2],
    )

    mie_table_file: Optional[FilePath] = Field(
        description=(
            "rtsos mie table generated via ISOFIT. "
            "This can be prebuilt and passed into the RT build"
        ),
        examples=[None, "mie/model-1_fmf0.50_rh0.80/mie_table.h5"],
    )

    template_file: Optional[FilePath] = Field(
        description=(
            "MODTRAN template file providing the scene geometry (solar zenith, "
            "PARM2) and day of year (IDAY), as for the other engines"
        ),
        examples=["modtran_template.json"],
    )

    numerics: RtsosNumerics = Field(
        description="Numerical settings for rtsos_rao_dg",
    )

    keep_raw: bool = Field(
        description="Keep the raw RTSOS working directories and outputs",
        examples=[False],
    )

    @field_validator("aerosol_model")
    @classmethod
    def check_aerosol_model(cls, value: int) -> int:
        if value != -1 and not 1 <= value <= 20:
            raise ValueError(
                f"aerosol_model must be -1 or 1-20 (dust models 21-30 are not supported), got {value}"
            )
        return value

    @model_validator(mode="after")
    def check_relative_humidity(self):
        """
        Models 1-20 take a relative humidity from RTSOS's table (RTSOS
        would only warn and use the nearest one).
        """
        on_table = any(abs(self.relative_humidity - rh) < 1e-9 for rh in RTSOS_TABLE_RH)
        if self.aerosol_model != -1 and not on_table:
            raise ValueError(
                f"relative_humidity {self.relative_humidity} is not in RTSOS's table for "
                f"aerosol_model {self.aerosol_model}; use one of "
                + ", ".join(f"{rh:.2f}" for rh in RTSOS_TABLE_RH)
            )
        return self
