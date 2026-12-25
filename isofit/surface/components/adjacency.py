"""Brightness of the surroundings relative to the background reflectance."""

from __future__ import annotations

import numpy as np

from isofit.surface.components.base import SurfaceComponent
from isofit.surface.surface import DefaultState

DefaultAlphaPrior = DefaultState(
    bounds=[0.5, 1.5],
    scale=1.0,
    prior_mean=1.0,
    prior_sigma=0.1,
    init=1.0,
)


class AdjacencyComponent(SurfaceComponent):
    """Scales the background reflectance by a single factor, ALPHA."""

    name = "adjacency"

    def __init__(self, surface: CompositeSurface, full_config: Config):
        super().__init__(surface, full_config)

        prior = full_config.forward_model.surface.statevector.ALPHA or DefaultAlphaPrior
        self.statevec_names = ["ALPHA"]
        self.owned = [("dir_dif", "dif_dif")]
        self.bounds = [list(prior.bounds)]
        self.scale = [prior.scale]
        self.init = [prior.init]
        self.mean = np.array([prior.prior_mean], dtype=float)
        self.sigma = float(prior.prior_sigma)

    def xa(self, x_surface, geom):
        return self.mean

    def Sa(self, x_surface, geom):
        return tuple(np.array([[self.sigma**power]]) for power in (2, -2, -1))

    def fit(self, rfl, geom):
        return rfl, np.array([self.surface.init[self.idx[0]]])

    def rho(self, x_surface, geom, rho):
        if rho.dif_dif is None:
            raise ValueError("The adjacency component needs a background reflectance")
        # The bounds also turn fill values into valid ones
        alpha = np.clip(x_surface[self.idx[0]], *self.surface.bounds[self.idx[0]])
        background = alpha * rho.dif_dif

        return rho._replace(dir_dif=background, dif_dif=background)

    def drho_dx(self, x_surface, geom):
        return np.reshape(geom.bg_rfl, (-1, 1))

    def summarize(self, x_surface, geom):
        return f"Alpha: {x_surface[self.idx[0]]:5.3f}"
