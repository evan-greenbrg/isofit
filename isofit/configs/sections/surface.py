"""
Surface configuration for ISOFIT.

This module defines surface model configuration including surface type,
priors, multi-surface mode, terrain handling, and surface state vector
parameters for temperature and glint effects.
"""

from pathlib import Path
from typing import Dict, Literal, Optional

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FilePath,
    NonNegativeInt,
    field_validator,
    model_validator,
)
from scipy.io import loadmat

from isofit.configs.base import SectionModel
from isofit.configs.sections.statevector import (
    StateVectorConfig,
    StateVectorElementConfig,
)

SurfaceCategory = Literal[
    "surface",
    "multicomponent_surface",
    "glint_model_surface",
    "thermal_surface",
    "lut_surface",
]

SurfaceComponentName = Literal["reflectance", "glint", "adjacency"]

# Statevector elements of each component, besides reflectance itself
COMPONENT_ELEMENTS = {
    "reflectance": [],
    "glint": ["SKY_GLINT", "SUN_GLINT"],
    "adjacency": ["ALPHA"],
}

COMPONENTS_DESCRIPTION = (
    "Parts of the surface state, in any order. 'reflectance' is required, and 'glint' "
    "adds sun and sky glint. 'adjacency' scales the background reflectance and needs "
    "use_background_rfl. When set, the surface is assembled from these instead of "
    "the class named by surface_category"
)


def validate_components(components: Optional[list[str]]) -> Optional[list[str]]:
    """
    Check that a component list includes reflectance and has no duplicates.
    """
    if components is None:
        return components
    if "reflectance" not in components:
        raise ValueError("components must include 'reflectance'")
    if len(set(components)) != len(components):
        raise ValueError(f"components has duplicates: {components}")

    return components


def category_from_components(
    components: Optional[list[str]], category: Optional[str]
) -> Optional[str]:
    """
    Surface category equivalent to a component list, which other code uses to tell
    whether a surface has glint. Raises if a different category is given.
    """
    if components is None:
        return category
    implied = (
        "glint_model_surface" if "glint" in components else "multicomponent_surface"
    )
    if category not in (None, implied):
        raise ValueError(
            f"surface_category {category!r} contradicts components {components}, "
            f"which correspond to {implied!r}"
        )

    return implied


def statevector_mismatches(
    file: Path, configured: Dict[str, StateVectorElementConfig]
) -> list[str]:
    """
    Compare configured statevector elements with those stored in a surface file.

    Parameters
    ----------
    file : Path
        Surface model file (.mat format). If it doesn't exist yet (e.g. it is
        built later by ``isofit surface_model``), nothing is compared.
    configured : dict[str, StateVectorElementConfig]
        Configured statevector elements by name. Elements stored in the file
        but not configured here are skipped, as are fields missing from the
        file. Values unset (NaN) in both are considered equal.

    Returns
    -------
    list[str]
        One ``"NAME: field (file)"`` entry per mismatching value.
    """
    if not file.exists():
        return []

    mismatch = []
    model_dict = loadmat(file)
    for i, name in enumerate(model_dict.get("statevec_names", [])):
        name = name.strip()
        if name not in configured:
            continue
        for key in StateVectorElementConfig.model_fields:
            if key not in model_dict:
                continue
            values = model_dict[key]
            if key == "bounds":
                stored = np.reshape(values, (-1, 2))[i]
            else:
                stored = np.ravel(values)[i]
            value = getattr(configured[name], key)
            if not np.allclose(value, stored, equal_nan=True):
                mismatch.append(f"{name}: {key} ({file})")

    return mismatch


class SurfaceStateVectorConfig(StateVectorConfig):
    """
    Surface state vector configuration.

    Defines surface parameters that can be optimized during inversion,
    including surface temperature for thermal retrievals and glint parameters
    for water surfaces.

    Examples
    --------
    The ``default`` base config retrieves no surface parameters beyond
    reflectance:

    >>> from isofit.configs.sections.surface import SurfaceStateVectorConfig
    >>> SurfaceStateVectorConfig().get_element_names()
    []

    The ``thermal`` and ``glint`` base configs add their own elements:

    >>> SurfaceStateVectorConfig(base="thermal").get_element_names()
    ['SURF_TEMP_K']
    >>> SurfaceStateVectorConfig(base="glint").get_element_names()
    ['SKY_GLINT', 'SUN_GLINT']
    >>> ssv = SurfaceStateVectorConfig(
    ...     base="thermal",
    ...     SURF_TEMP_K={"bounds": [250.0, 350.0]},
    ... )
    >>> ssv.get_all_bounds()
    [[250.0, 350.0]]

    Notes
    -----
    Glint parameters are primarily used for aquatic remote sensing applications
    where specular reflection from the water surface is significant.
    """

    section = "forward_model.surface.statevector"

    SURF_TEMP_K: Optional[StateVectorElementConfig] = Field(
        description=(
            "Surface temperature in Kelvin. Used for thermal emission modeling in "
            "thermal infrared (TIR) retrievals"
        )
    )
    SKY_GLINT: Optional[StateVectorElementConfig] = Field(
        description=(
            "Sky glint parameter for modeling specular reflection of sky radiance "
            "from water surfaces"
        )
    )
    SUN_GLINT: Optional[StateVectorElementConfig] = Field(
        description=(
            "Sun glint parameter for modeling specular reflection of direct solar "
            "radiance from water surfaces"
        )
    )
    ALPHA: Optional[StateVectorElementConfig] = Field(
        description="Factor on the background reflectance, for adjacency effects"
    )


class SubSurfaceConfig(BaseModel):
    """
    Configuration for one surface class in multi-surface mode.

    Each entry of :attr:`SurfaceConfig.Surfaces` maps a classification value
    to the surface model used for those pixels. When a class is processed,
    :meth:`SurfaceConfig.update_from_subconfig` copies these settings onto the
    active surface config.

    Notes
    -----
    Any other key (e.g. ``terrain_style``, ``max_slope``) is kept as-is and
    overwrites the matching :class:`SurfaceConfig` field for this class.
    """

    model_config = ConfigDict(extra="allow")

    surface_category: SurfaceCategory = Field(
        description="Type of surface model for this class",
        examples=["multicomponent_surface"],
    )
    surface_file: Path = Field(
        description=(
            "Path to the surface model file (.mat format) for this class. Need not "
            "exist at load time, as it may be built later (e.g. by "
            "``isofit surface_model``)"
        ),
        examples=["veg_prior.mat"],
    )
    surface_int: NonNegativeInt = Field(
        description="Value of this class in the surface classification file",
        examples=[1],
    )
    components: Optional[list[SurfaceComponentName]] = Field(
        default=None,
        description=COMPONENTS_DESCRIPTION,
        examples=[["reflectance", "glint"]],
    )
    statevector: Dict[str, StateVectorElementConfig] = Field(
        default_factory=dict,
        description=(
            "Non-reflectance statevector elements expected in ``surface_file``. Only "
            "used by :meth:`SurfaceConfig.get_config_issues`; runs use "
            ":attr:`SurfaceConfig.statevector`"
        ),
    )
    rt_statevector_elements: Dict[str, StateVectorElementConfig] = Field(
        default_factory=dict,
        description=(
            "Experimental: statevector elements added to the atmosphere for this class"
        ),
    )

    _validate_components = field_validator("components")(validate_components)

    @model_validator(mode="after")
    def _check_category(self):
        category_from_components(self.components, self.surface_category)
        return self

    def statevector_mismatches(
        self, base: Dict[str, StateVectorElementConfig]
    ) -> list[str]:
        """
        Compare the statevector configured for this class with its surface file.

        Parameters
        ----------
        base : dict[str, StateVectorElementConfig]
            Statevector elements configured for the parent surface. This
            class's own ``statevector`` overrides them by name.

        Returns
        -------
        list[str]
            Mismatches found, see :func:`statevector_mismatches`.
        """
        return statevector_mismatches(self.surface_file, {**base, **self.statevector})


class SurfaceConfig(SectionModel):
    """
    Surface configuration.

    Configures surface reflectance model including surface type, priors,
    multi-surface mode for classification-based processing, terrain handling,
    and surface state vector parameters.

    Examples
    --------
    The ``default`` base config leaves the surface model unset:

    >>> from isofit.configs.sections.surface import SurfaceConfig
    >>> surf = SurfaceConfig()
    >>> surf.surface_category is None, surf.terrain_style
    (True, 'flat')

    The use-case base configs select a surface model; only the scene-specific
    surface file needs to be supplied:

    >>> surf = SurfaceConfig(base="vswir", surface_file="surface_priors.mat")
    >>> surf.surface_category
    'multicomponent_surface'
    >>> SurfaceConfig(base="thermal").surface_category
    'thermal_surface'

    Multi-surface configuration example (the classification file must exist):

    >>> multi_surf = SurfaceConfig(
    ...     multi_surface_flag=True,
    ...     surface_class_file="classification.hdr",
    ...     Surfaces={
    ...         "vegetation": {
    ...             "surface_category": "multicomponent_surface",
    ...             "surface_file": "veg_prior.mat",
    ...             "surface_int": 1,
    ...         },
    ...         "soil": {
    ...             "surface_category": "multicomponent_surface",
    ...             "surface_file": "soil_prior.mat",
    ...             "surface_int": 2,
    ...         },
    ...     },
    ... )

    Notes
    -----
    The surface model is critical for accurate atmospheric correction. Poor
    surface priors or incorrect surface type selection can degrade retrieval
    quality.

    Multi-surface mode allows using different priors for different surface
    types (vegetation, soil, water, etc.) based on a classification map,
    improving retrieval accuracy in heterogeneous scenes.

    See Also
    --------
    SurfaceStateVectorConfig : Surface parameters for optimization
    SubSurfaceConfig : Per-class configuration in multi-surface mode
    """

    section = "forward_model.surface"

    multi_surface_flag: bool = Field(
        description=(
            "Enable multi-surface mode, where different surface models are used "
            "based on a classification map"
        ),
        examples=[False],
    )

    use_background_rfl: bool = Field(
        description="Use background reflectance for spatial inference",
        examples=[False],
    )

    # Not a FilePath: the file may be built after the config is written
    # (e.g. by `isofit surface_model`)
    surface_file: Optional[Path] = Field(
        description=(
            "Path to the surface model file (.mat format) containing reflectance "
            "priors, basis vectors, and covariance information. Need not exist yet, "
            "as it may be built later by ``isofit surface_model``"
        ),
        examples=["surface_priors.mat"],
    )

    surface_category: Optional[SurfaceCategory] = Field(
        description=(
            "Type of surface model to use. Determines which surface class is "
            "instantiated"
        ),
        examples=[
            "surface",
            "multicomponent_surface",
            "glint_model_surface",
            "thermal_surface",
            "lut_surface",
        ],
    )

    components: Optional[list[SurfaceComponentName]] = Field(
        description=COMPONENTS_DESCRIPTION,
        examples=[["reflectance"], ["reflectance", "glint"]],
    )

    surface_class_file: Optional[FilePath] = Field(
        description=(
            "Path to surface classification file (ENVI format) for multi-surface mode"
        ),
        examples=["classification.hdr"],
    )

    base_surface_class_file: Optional[FilePath] = Field(
        description=(
            "Path to base surface classification file for hierarchical classification"
        ),
        examples=["base_classification.hdr"],
    )

    Surfaces: Dict[str, SubSurfaceConfig] = Field(
        description=(
            "Multi-surface configuration mapping surface class names to their "
            "configurations"
        )
    )

    wavelength_file: Optional[FilePath] = Field(
        description="Path to wavelength file for surface model spectral sampling",
        examples=["wavelengths.txt"],
    )

    select_on_init: bool = Field(
        description=(
            "Force use of the initialization state and never change the surface "
            "model selection"
        ),
        examples=[True],
    )

    selection_metric: Literal["Euclidean", "SGA", "SpecAngle"] = Field(
        description=(
            "Metric for selecting the surface prior component: Euclidean distance, "
            "SGA (Spectral Gradient Angle), or SpecAngle (spectral angle)"
        ),
        examples=["Euclidean", "SGA", "SpecAngle"],
    )

    statevector: SurfaceStateVectorConfig = Field(
        description="Surface state vector configuration for temperature and glint",
    )

    emissivity_for_surface_T_init: float = Field(
        description=(
            "Initial emissivity value for surface temperature estimation. 0.98 is "
            "recommended by Glynn Hulley for most surfaces"
        ),
        examples=[0.98],
    )

    terrain_style: Literal["flat", "dem", "solved"] = Field(
        description=(
            "Style of terrain to use in the forward model: 'flat' assumes a level "
            "surface, 'dem' uses a digital elevation model, 'solved' optimizes "
            "terrain parameters"
        ),
        examples=["flat", "dem", "solved"],
    )

    max_slope: float = Field(
        description=(
            "Maximum slope in degrees for LUT calculations. Only relevant for "
            "terrain_style='dem'"
        ),
        examples=[90.0],
    )

    refractive_index_path: str = Field(
        description="Path to refractive index data for water surface modeling",
        examples=["data/refractive_index.txt"],
    )

    _validate_components = field_validator("components")(validate_components)

    @model_validator(mode="after")
    def _set_category(self):
        self.surface_category = category_from_components(
            self.components, self.surface_category
        )
        return self

    def update_from_subconfig(self, subconfig: SubSurfaceConfig):
        """
        Overwrite fields from a per-class multi-surface sub-config.

        In multi-surface mode each surface class carries its own settings; this
        copies them onto the active ``SurfaceConfig``. Structural fields that
        describe the multi-surface machinery itself (or the state vector) are
        never overwritten, and unknown keys are ignored.

        Parameters
        ----------
        subconfig : SubSurfaceConfig
            Settings for the selected surface class.
        """
        keys_to_ignore = {
            "multi_surface_flag",
            "Surfaces",
            "surface_class_file",
            "base_surface_class_file",
            "statevector",
        }

        # Iterating a model yields its declared fields followed by its extras
        for key, value in subconfig:
            if key in keys_to_ignore:
                continue
            if key in type(self).model_fields:
                setattr(self, key, value)

    def get_config_issues(self) -> tuple[list[str], list[str]]:
        """
        Check the config for completeness and against the surface model files.

        These checks run from :meth:`isofit.configs.Config.get_config_errors`
        rather than at validation time: base configs (e.g. ``default.yml``)
        intentionally leave the surface file unset, and the surface model files
        may not have been built yet when the config is loaded.

        Returns
        -------
        tuple[list[str], list[str]]
            Errors and warnings found.

        Notes
        -----
        Checks performed:
        - Outside multi-surface mode, surface_file and surface_category must be set
        - The adjacency component requires use_background_rfl
        - With components, configured statevector elements must belong to one
        - Statevector elements (e.g. SURF_TEMP_K) configured for each surface
          file should match those stored in it; a mismatch is a warning, as the
          configured values are used. The base statevector applies to every
          file, and a sub-surface's own statevector overrides it for that
          sub-surface's file. Files that don't exist yet are skipped
        """
        errors, warnings = [], []

        if not self.Surfaces:
            if self.surface_file is None:
                errors.append(
                    "surface_file not specified. All current supported surface models require surface_file to be provided"
                )
            if self.surface_category is None:
                errors.append("surface->surface_category or Surfaces must be specified")

        elements, names = self.statevector.get_elements()
        statevector = dict(zip(names, elements))

        # A sub-surface's own use_background_rfl overrides the shared one
        surfaces = [(self.components, self.use_background_rfl)]
        surfaces += [
            (
                sub.components,
                getattr(sub, "use_background_rfl", self.use_background_rfl),
            )
            for sub in self.Surfaces.values()
        ]
        if any(
            "adjacency" in (components or []) and not background
            for components, background in surfaces
        ):
            errors.append("The adjacency component requires use_background_rfl")

        # In multi-surface mode the statevector is shared by surfaces that differ
        if self.components and not self.Surfaces:
            known = [e for c in self.components for e in COMPONENT_ELEMENTS[c]]
            unused = [name for name in names if name not in known]
            if unused:
                errors.append(
                    f"surface statevector elements {unused} don't belong to any of "
                    f"the components {self.components}"
                )

        mismatch = []
        if self.surface_file is not None:
            mismatch += statevector_mismatches(self.surface_file, statevector)
        for sub_surface in self.Surfaces.values():
            mismatch += sub_surface.statevector_mismatches(statevector)

        if mismatch:
            warnings.append(
                "Configured non-reflectance surface statevector elements do not "
                "match .mat file.\nRun will use configured values in the config."
                "\nMismatching values:\n" + "\n".join(mismatch)
            )

        return errors, warnings
