"""A surface assembled from components listed in the config."""

from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag

from isofit.core.common import PriorUpdate
from isofit.surface.components import COMPONENTS
from isofit.surface.surface import Rho, Surface

# Components of the surface categories that this class replaces
CATEGORIES = {
    "multicomponent_surface": ["reflectance"],
    "glint_model_surface": ["reflectance", "glint"],
}


class CompositeSurface(Surface):
    """Combines components into one surface state.

    Reflectance comes first, then the other elements in alphabetical order. Each
    component states which reflectance terms its elements change. The container
    turns that into radiance, so components hold no radiative transfer.
    """

    def __init__(self, full_config: Config):
        super().__init__(full_config)

        self.wl = self.model_dict["wl"][0]
        self.n_wl = len(self.wl)
        fwhm = self.model_dict.get("fwhm", [])
        self.fwhm = fwhm[0] if len(fwhm) else []
        self.multipart_transmittance = (
            full_config.forward_model.atmosphere.multipart_transmittance
        )

        config = full_config.forward_model.surface
        names = config.components or CATEGORIES[config.surface_category]
        if "glint" in names and not self.multipart_transmittance:
            raise ValueError("Surfaces with glint require multipart_transmittance")
        built = [COMPONENTS[name](self, full_config) for name in names]
        built.sort(key=lambda c: (c.name != "reflectance", c.statevec_names))
        self.components = {component.name: component for component in built}

        owned = []
        for component in built:
            start = len(self.statevec_names)
            self.statevec_names.extend(component.statevec_names)
            component.idx = np.arange(start, len(self.statevec_names))
            self.bounds.extend(component.bounds)
            self.scale.extend(component.scale)
            self.init.extend(component.init)
            owned.extend(component.owned)

        self.n_state = len(self.statevec_names)
        self.idx_surface = np.arange(self.n_state)
        self.idx_lamb = self.components["reflectance"].idx
        self.analytical_iv_idx = np.arange(self.n_state)
        # Which light an element of the target reflects: all of it, only direct or
        # only diffuse. One row for each of these, one column per state element
        self.reflects = np.array(
            [
                [terms == light for terms in owned]
                for light in [("dir_dir", "dif_dir"), ("dir_dir",), ("dif_dir",)]
            ],
            dtype=float,
        )

    def xa(self, x_surface, geom):
        """Prior mean."""
        return np.concatenate([c.xa(x_surface, geom) for c in self.components.values()])

    def Sa(self, x_surface, geom):
        """Prior covariance, with its inverse and inverse square root. Components
        are independent of each other."""
        blocks = [c.Sa(x_surface, geom) for c in self.components.values()]

        return tuple(block_diag(*matrices) for matrices in zip(*blocks))

    def heuristic_prior_update(self, x_surface, geom, pixel_heuristic_priors):
        """Pixel-specific prior values of all components."""
        updates = [
            c.heuristic_prior_update(x_surface, geom, pixel_heuristic_priors)
            for c in self.components.values()
        ]

        return PriorUpdate(
            *(tuple(map(np.concatenate, zip(*field))) for field in zip(*updates))
        )

    def fit_params(self, rfl_meas, geom, *args):
        """First guess of the state from a reflectance estimate."""
        x_surface = np.zeros(self.n_state)
        rfl = np.asarray(rfl_meas)
        # Reflectance takes whatever the other components leave
        for component in reversed(self.components.values()):
            rfl, x_surface[component.idx] = component.fit(rfl, geom)

        return x_surface

    def calc_lamb(self, x_surface, geom):
        """Lambertian reflectance."""
        return x_surface[self.idx_lamb]

    def calc_rho(self, x_surface, geom):
        """All four reflectance terms. Without a background reflectance the
        surroundings are taken to equal the target."""
        zeros = np.zeros(self.n_wl)
        rho = Rho(zeros, zeros, *self.background(geom))
        for component in self.components.values():
            rho = component.rho(x_surface, geom, rho)

        return rho.tied()

    def calc_rfl(self, x_surface, geom):
        """Reflectance of the target for direct and for diffuse downward light."""
        rho = self.calc_rho(x_surface, geom)

        return rho.dir_dir, rho.dif_dir

    def drfl_dsurface(self, x_surface, geom):
        """Derivative of the reflectance terms that each state element changes."""
        return np.hstack([c.drho_dx(x_surface, geom) for c in self.components.values()])

    def drdn_target(self, rho, L_tot, s_alb, L_dir_dir, L_dir_dif, L_dif_dir):
        """Derivative of radiance with respect to the target's reflectance of all
        light, of direct light and of diffuse light."""
        homogeneous = L_tot / (1 - s_alb * rho.dif_dir) ** 2
        if not self.multipart_transmittance:
            zeros = np.zeros_like(L_tot)
            return np.stack([homogeneous, zeros, zeros], axis=1)

        reflectance = homogeneous
        if self.use_background_rfl:
            reflectance = L_dir_dir + L_dif_dir / (1 - s_alb * rho.dif_dir)
        direct = L_dir_dir + L_dir_dif

        return np.stack([reflectance, direct, homogeneous - direct], axis=1)

    def drdn_dsurface(
        self,
        rho,
        drfl_dsurface,
        dLs_dsurface,
        s_alb,
        t_total_up,
        L_tot,
        L_dir_dir=None,
        L_dir_dif=None,
        L_dif_dir=None,
        L_dif_dif=None,
    ):
        """Derivative of radiance with respect to the surface state. No component
        emits, so the emission terms are unused."""
        drdn_target = self.drdn_target(
            rho=rho,
            L_tot=L_tot,
            s_alb=s_alb,
            L_dir_dir=L_dir_dir,
            L_dir_dif=L_dir_dif,
            L_dif_dir=L_dif_dir,
        )

        return (drdn_target @ self.reflects) * drfl_dsurface

    def analytical_model(
        self,
        L_tot,
        geom,
        rho_dif_dif=None,
        s_alb=None,
        L_dir_dir=None,
        L_dir_dif=None,
        L_dif_dir=None,
        L_dif_dif=None,
    ):
        """Linear model of radiance for the AOE inner loop (Susiluoto, 2025).

        Not a derivative: light trapped between surface and atmosphere is held
        fixed at rho_dif_dif, and so is the background's own radiance.
        """
        if rho_dif_dif is None:
            rho_dif_dif = geom.bg_rfl
        if self.use_background_rfl:
            reflectance = L_dir_dir + L_dif_dir
        else:
            reflectance = L_tot / (1 - s_alb * rho_dif_dif)
        coefficients = [reflectance, np.zeros_like(L_tot), np.zeros_like(L_tot)]
        if self.multipart_transmittance:
            coefficients[1:] = [L_dir_dir, L_dif_dir]

        # The derivatives don't depend on the state, since rho is linear in it
        drfl_dsurface = self.drfl_dsurface(np.array(self.init), geom)

        return (np.stack(coefficients, axis=1) @ self.reflects) * drfl_dsurface

    def summarize(self, x_surface, geom):
        """Summary of state vector."""
        if len(x_surface) < 1:
            return ""

        return " ".join(c.summarize(x_surface, geom) for c in self.components.values())
