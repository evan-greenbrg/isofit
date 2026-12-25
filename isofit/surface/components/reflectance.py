"""Per-channel reflectance with a multicomponent Gaussian prior."""

from __future__ import annotations

import numpy as np
from scipy.linalg import norm

from isofit.core.common import svd_inv_sqrt
from isofit.surface.components.base import SurfaceComponent
from isofit.surface.distance import (
    euclidean_distance,
    spectral_angle_distance,
    spectral_gradient_angle,
)

NORMS = {
    "Euclidean": norm,
    "RMS": lambda r: np.sqrt(np.mean(pow(r, 2))),
    "None": lambda r: 1.0,
}


class ReflectanceComponent(SurfaceComponent):
    """Lambertian reflectance, one element per channel.

    The prior is the closest of a set of Gaussians. They are defined for normalized
    spectra and scaled by the brightness of the first guess.
    """

    name = "reflectance"

    def __init__(self, surface: CompositeSurface, full_config: Config):
        super().__init__(surface, full_config)
        config = full_config.forward_model.surface
        model = surface.model_dict

        self.component_means = model["means"]
        self.component_covs = model["covs"]
        self.n_comp = len(self.component_means)

        self.normalize = str(np.squeeze(model["normalize"]))
        if self.normalize not in NORMS:
            raise ValueError(f"Unrecognized Normalization: {self.normalize}")

        self.selection_metric = config.selection_metric
        self.select_on_init = config.select_on_init

        rmin, rmax = -0.05, 2.0
        self.statevec_names = [
            "RFL_%04i_%.3f" % (float(w), float(str(w % 1))) for w in surface.wl
        ]
        n = len(self.statevec_names)
        self.bounds = [[rmin, rmax] for _ in range(n)]
        self.scale = [1.0] * n
        self.init = [0.15 * (rmax - rmin) + rmin] * n
        self.owned = [("dir_dir", "dif_dir")] * n

        # Channels used for normalizing and for selecting the prior component
        refwl = np.atleast_1d(np.squeeze(model["refwl"]))
        self.idx_ref = np.array([np.argmin(abs(surface.wl - w)) for w in refwl])
        self.mus = np.array([mean[self.idx_ref] for mean in self.component_means])

        self.Sa_inv_cached, self.Sa_inv_sqrt_cached = [], []
        for cov in self.component_covs:
            # Scaled for conditioning, then undone
            scale = np.mean(np.diag(cov))
            inverse, inverse_sqrt = svd_inv_sqrt(cov / scale)
            self.Sa_inv_cached.append(inverse / scale)
            self.Sa_inv_sqrt_cached.append(inverse_sqrt / np.sqrt(scale))

    def norm(self, lamb_ref):
        return NORMS[self.normalize](lamb_ref)

    def calc_lamb(self, x_surface):
        return x_surface[self.idx]

    def component(self, x_surface, geom):
        """Index of the prior component closest to the reflectance.

        With select_on_init the first guess in geom decides, and the choice is
        stored there for the rest of the inversion.
        """
        if self.n_comp <= 1:
            return 0
        if hasattr(geom, "surf_cmp_init"):
            return geom.surf_cmp_init

        from_init = self.select_on_init and hasattr(geom, "x_surf_init")
        lamb = self.calc_lamb(geom.x_surf_init if from_init else x_surface)
        lamb_ref = lamb[self.idx_ref]
        lamb_ref = lamb_ref / self.norm(lamb_ref)

        if self.selection_metric == "SGA":
            wl_ref = self.surface.wl[self.idx_ref]
            distances = spectral_gradient_angle(lamb_ref, self.mus, wl_ref)
        elif self.selection_metric == "SpecAngle":
            distances = spectral_angle_distance(lamb_ref, self.mus)
        elif self.selection_metric == "Euclidean":
            distances = euclidean_distance(lamb_ref, self.mus)
        else:
            raise ValueError(
                f"Surface component selection metric not valid: {self.selection_metric}"
            )

        closest = np.argmin(distances)
        if from_init:
            geom.surf_cmp_init = closest

        return closest

    def prior_norm(self, x_surface, geom):
        """Brightness that scales the prior. Taken from the first guess when geom
        holds one, so that the prior stays constant during an inversion."""
        lamb = self.calc_lamb(getattr(geom, "x_surf_init", x_surface))

        return self.norm(lamb[self.idx_ref])

    def xa(self, x_surface, geom):
        ci = self.component(x_surface, geom)

        return self.component_means[ci] * self.prior_norm(x_surface, geom)

    def Sa(self, x_surface, geom):
        ci = self.component(x_surface, geom)
        scale = self.prior_norm(x_surface, geom)

        return (
            self.component_covs[ci] * scale**2,
            self.Sa_inv_cached[ci] / scale**2,
            self.Sa_inv_sqrt_cached[ci] / scale,
        )

    def fit(self, rfl, geom):
        if len(rfl) != len(self.idx):
            raise ValueError("Mismatched reflectances")
        low, high = np.array([self.surface.bounds[i] for i in self.idx]).T

        # Unlike clip, these replace NaN with the upper limit
        lamb = np.fmax(low + 0.001, np.fmin(high - 0.001, rfl))

        return np.zeros_like(lamb), lamb

    def rho(self, x_surface, geom, rho):
        lamb = self.calc_lamb(x_surface)

        return rho._replace(dir_dir=rho.dir_dir + lamb, dif_dir=rho.dif_dir + lamb)

    def drho_dx(self, x_surface, geom):
        return np.eye(len(self.idx))

    def summarize(self, x_surface, geom):
        return "Component: %i" % self.component(x_surface, geom)
