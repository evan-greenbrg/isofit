"""Interface of the parts that make up a composite surface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

import numpy as np

from isofit.core.common import PriorUpdate


class Rho(NamedTuple):
    """Target reflectance for direct and diffuse downward light."""

    dir_dir: np.ndarray
    dif_dir: np.ndarray


class SurfaceComponent(ABC):
    """One part of the surface state, with its prior and effect on reflectance.

    Methods take the full surface state. The container assigns idx, the position
    of this component's elements in it. Bounds and initial values are read from the
    container, so that changes made there apply.
    """

    name: str

    def __init__(self, surface: CompositeSurface, full_config: Config):
        self.surface = surface
        self.statevec_names: list[str] = []
        self.bounds: list[list[float]] = []
        self.scale: list[float] = []
        self.init: list[float] = []
        # Rho fields that each state element changes
        self.owned: list[tuple[str, ...]] = []
        self.idx: np.ndarray = None

    @abstractmethod
    def xa(self, x_surface, geom):
        """Prior mean of this component's elements."""

    @abstractmethod
    def Sa(self, x_surface, geom):
        """Prior covariance of this component's elements, with its true inverse
        and inverse square root."""

    @abstractmethod
    def fit(self, rfl, geom):
        """First guess from a reflectance estimate. Returns the reflectance left
        for the other components, and this component's elements."""

    @abstractmethod
    def rho(self, x_surface, geom, rho):
        """Applies this component to the reflectance terms."""

    @abstractmethod
    def drho_dx(self, x_surface, geom):
        """Derivative of the owned reflectance terms, one column per element."""

    def heuristic_prior_update(self, x_surface, geom, pixel_heuristic_priors):
        """Pixel-specific prior values, indexed by the full surface state."""
        return PriorUpdate()

    def summarize(self, x_surface, geom):
        return ""
