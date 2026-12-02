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
    model_validator,
)

from isofit.configs.base import SectionModel

from . import standardName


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


class RtsosGasProvider(BaseModel):
    """
    One source of prebuilt gas cross-section tables, valid over a wavelength range.
    """

    model_config = ConfigDict(extra="forbid")

    name: Literal["rtsos", "hitran_ext"] = Field(
        description=(
            "Table source: ``rtsos`` (RTSOS Gas_Absorption_Coefficients) or "
            "``hitran_ext`` (prebuilt HITRAN extension in the same HDF5 layout)"
        ),
        examples=["rtsos"],
    )

    path: str = Field(
        description="Directory containing the prebuilt cross-section files",
        examples=["/opt/rtsos/data/Gas_Absorption_Coefficients"],
    )

    start_nm: float = Field(
        gt=0,
        description="Start of the wavelength range served by this provider (nm)",
        examples=[396.0],
    )

    end_nm: float = Field(
        gt=0,
        description="End of the wavelength range served by this provider (nm)",
        examples=[2300.0],
    )

    gases: list[str] = Field(
        min_length=1,
        description="Gases read from this provider",
        examples=[["H2O", "CO2", "CH4"]],
    )

    @model_validator(mode="after")
    def check_range(self):
        if self.end_nm <= self.start_nm:
            raise ValueError(
                f"Gas provider {self.name!r}: end_nm ({self.end_nm}) must be greater "
                f"than start_nm ({self.start_nm})"
            )
        return self


class RtsosGrid(BaseModel):
    """
    Monochromatic RT wavelength grid (backbone plus optional refinement).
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
        description="Number of backbone wavelengths",
        examples=[28],
    )

    spacing: Literal["log"] = Field(
        description="Backbone spacing. ``log``: evenly spaced in ln(wavelength)",
        examples=["log"],
    )

    refine: Optional[list[tuple[float, float, float]]] = Field(
        description=(
            "Refinement segments (start_nm, end_nm, step_nm) added to the backbone. "
            "Only used with gas_mode ``layer``"
        ),
        examples=[None, [(755.0, 775.0, 0.5)]],
    )

    @model_validator(mode="after")
    def check_range(self):
        if self.end_nm <= self.start_nm:
            raise ValueError(
                f"grid: end_nm ({self.end_nm}) must be greater than start_nm ({self.start_nm})"
            )
        for seg in self.refine or []:
            a, b, step = seg
            if not (a < b and step > 0):
                raise ValueError(
                    f"grid.refine segment {seg} must satisfy start < end and step > 0"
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
    >>> rtsos = RtsosConfig(base="rtsos", sensor_altitude_km=[5.5])
    >>> rtsos.name, rtsos.sensor_altitude_km
    ('rtsos', [5.5])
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
        description="RTSOS data directory (Mie database, auxiliary profiles)",
        examples=["/opt/rtsos/data"],
    )

    grid: RtsosGrid = Field(
        description="Monochromatic RT wavelength grid",
    )

    gas_mode: Literal["external", "layer"] = Field(
        description=(
            "``external``: gas-free RT, gas applied as a separate transmittance. "
            "``layer``: per-layer gas optical depth inside the RT (can be implemented)"
        ),
        examples=["external"],
    )

    gas_providers: list[RtsosGasProvider] = Field(
        min_length=1,
        description="Ordered, non-overlapping sources of prebuilt gas cross sections",
    )

    gas_bin_nm: Optional[float] = Field(
        gt=0,
        description="Optional binning of the gas-table grid (nm). Null keeps the native grid",
        examples=[None, 0.02],
    )

    aerosol_model: int = Field(
        description="RTSOS built-in aerosol model index (IAEROSOL)",
        examples=[-1],
    )

    fine_mode_fraction: float = Field(
        ge=0,
        le=1,
        description=(
            "Fine-mode volume fraction (RTSOS AeroFMF). Used only with "
            "aerosol_model -1; models 11-20 use their own value"
        ),
        examples=[0.5],
    )

    relative_humidity: float = Field(
        ge=0,
        lt=1,
        description="Relative humidity used for aerosol hygroscopic growth (0-1)",
        examples=[0.8],
    )

    aerosol_scale_height_km: float = Field(
        gt=0,
        description="Scale height of the exponential aerosol vertical profile (km)",
        examples=[2.0],
    )

    sensor_altitude_km: Optional[list[float]] = Field(
        description="Airborne sensor altitude(s) above the surface (km). Null for TOA only",
        examples=[None, [5.5]],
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

    @model_validator(mode="after")
    def check_consistency(self):
        """
        Cross-field checks.

        Raises
        ------
        ValueError
            If gas providers overlap or are unordered, refinement is requested
            without per-layer gas, or sensor altitudes are not positive.
        """
        provs = self.gas_providers
        for a, b in zip(provs[:-1], provs[1:]):
            if b.start_nm < a.end_nm:
                raise ValueError(
                    f"gas_providers must be ordered and non-overlapping: {a.name!r} "
                    f"ends at {a.end_nm} nm but {b.name!r} starts at {b.start_nm} nm"
                )

        if self.grid.refine and self.gas_mode != "layer":
            raise ValueError("grid.refine is only used with gas_mode 'layer'")

        if self.sensor_altitude_km is not None:
            if any(z <= 0 for z in self.sensor_altitude_km):
                raise ValueError("sensor_altitude_km values must be > 0")
            self.sensor_altitude_km = sorted(set(self.sensor_altitude_km))

        return self
