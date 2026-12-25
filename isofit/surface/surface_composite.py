"""A surface assembled from components listed in the config."""

from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag

from isofit.core.common import PriorUpdate
from isofit.surface.components import COMPONENTS, Rho
from isofit.surface.surface import Surface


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

        names = full_config.forward_model.surface.components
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
        # One row per reflectance term, one column per state element
        self.owned = np.array(
            [[term in terms for terms in owned] for term in Rho._fields], dtype=float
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

    def calc_rfl(self, x_surface, geom):
        """Reflectance of the target for direct and for diffuse downward light."""
        rho = Rho(dir_dir=np.zeros(self.n_wl), dif_dir=np.zeros(self.n_wl))
        for component in self.components.values():
            rho = component.rho(x_surface, geom, rho)

        return tuple(rho)

    def drfl_dsurface(self, x_surface, geom):
        """Derivative of the reflectance terms that each state element changes."""
        return np.hstack([c.drho_dx(x_surface, geom) for c in self.components.values()])

    def drdn_drho(
        self, L_tot, s_alb, rho_dif_dif, L_dir_dir, L_dir_dif, L_dif_dir, L_dif_dif
    ):
        """Derivative of radiance with respect to each of the Rho fields.

        Without a background reflectance the surroundings equal the target, so
        their terms are included.
        """
        D = 1 - s_alb * rho_dif_dif
        if not self.multipart_transmittance:
            return np.stack([L_tot / D**2, np.zeros_like(L_tot)], axis=1)

        L_target = L_dir_dir + L_dif_dir
        dir_dir = L_dir_dir
        dif_dir = L_dif_dir + L_target * (1 / D - 1)
        if not self.use_background_rfl:
            dir_dir = dir_dir + L_dir_dif
            dif_dir = (
                dif_dir
                + L_dif_dif
                + L_target * rho_dif_dif * s_alb / D**2
                + (L_dir_dif + L_dif_dif) * (1 / D**2 - 1)
            )

        return np.stack([dir_dir, dif_dir], axis=1)

    def drdn_dsurface(
        self,
        rho_dif_dif,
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
        drdn_drho = self.drdn_drho(
            L_tot=L_tot,
            s_alb=s_alb,
            rho_dif_dif=rho_dif_dif,
            L_dir_dir=L_dir_dir,
            L_dir_dif=L_dir_dif,
            L_dif_dir=L_dif_dir,
            L_dif_dif=L_dif_dif,
        )

        return (drdn_drho @ self.owned) * drfl_dsurface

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
        fixed at rho_dif_dif.
        """
        if rho_dif_dif is None:
            rho_dif_dif = geom.bg_rfl
        D = 1 - s_alb * rho_dif_dif
        if self.multipart_transmittance:
            L_dir, L_dif = L_dir_dir, L_dif_dir
            if not self.use_background_rfl:
                L_dir, L_dif = L_dir + L_dir_dif, L_dif + L_dif_dif
            coefficients = [L_dir, L_dif + (L_dir + L_dif) * (1 / D - 1)]
        else:
            coefficients = [L_tot / D, np.zeros_like(L_tot)]

        # The derivatives don't depend on the state, since rho is linear in it
        drfl_dsurface = self.drfl_dsurface(np.array(self.init), geom)

        return (np.stack(coefficients, axis=1) @ self.owned) * drfl_dsurface

    def summarize(self, x_surface, geom):
        """Summary of state vector."""
        if len(x_surface) < 1:
            return ""

        return " ".join(c.summarize(x_surface, geom) for c in self.components.values())
