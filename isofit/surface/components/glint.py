"""Sun and sky glint of a water surface."""

from __future__ import annotations

import numpy as np

from isofit.core import units
from isofit.core.common import PriorUpdate, eps, resample_spectrum
from isofit.surface.components.base import SurfaceComponent
from isofit.surface.surface import DefaultState

DefaultSkyGlintPrior = DefaultState(
    bounds=[0.0, 10.0],
    scale=1.0,
    prior_mean=0.65,
    prior_sigma=0.2,
    init=0.65,
)

DefaultSunGlintPrior = DefaultState(
    bounds=[0.0, 10.0],
    scale=1.0,
    prior_mean=0.02,
    prior_sigma=100.0,
    init=4.0,
)


class GlintComponent(SurfaceComponent):
    """Fresnel reflection of the sky and the sun, one magnitude each.

    Sky glint reflects diffuse light and sun glint direct light.
    """

    name = "glint"

    def __init__(self, surface: CompositeSurface, full_config: Config):
        super().__init__(surface, full_config)
        config = full_config.forward_model.surface

        sky = config.statevector.SKY_GLINT or DefaultSkyGlintPrior
        sun = config.statevector.SUN_GLINT or DefaultSunGlintPrior
        priors = (sky, sun)

        self.statevec_names = ["SKY_GLINT", "SUN_GLINT"]
        self.owned = [("dif_dir",), ("dir_dir",)]
        self.bounds = [list(prior.bounds) for prior in priors]
        self.scale = [prior.scale for prior in priors]
        self.init = [prior.init for prior in priors]
        self.mean = np.array([prior.prior_mean for prior in priors], dtype=float)
        self.sigma = np.array([prior.prior_sigma for prior in priors], dtype=float)

        # Columns are wavelength (nm) and refractive index
        index = np.loadtxt(config.refractive_index_path)
        self.real_ref_idx = resample_spectrum(
            index[:, 1], index[:, 0], surface.wl, self.load_fwhm(surface, full_config)
        )

    @staticmethod
    def load_fwhm(surface, full_config):
        """Channel widths from the surface model, or else from the instrument."""
        if len(surface.fwhm):
            return surface.fwhm

        table = np.loadtxt(full_config.forward_model.instrument.wavelength_file)
        if table.shape[1] < 2:
            raise ValueError("Glint needs channel widths in the wavelength file")
        fwhm = table[:, 1]

        return units.micron_to_nm(fwhm) if table[0, 0] < 100 else fwhm

    def xa(self, x_surface, geom):
        return self.mean

    def Sa(self, x_surface, geom):
        return (
            np.diag(self.sigma**2),
            np.diag(self.sigma**-2),
            np.diag(1 / self.sigma),
        )

    def fit(self, rfl, geom):
        """Takes sun glint from the near infrared, where water is dark. It is limited
        to the blue reflectance, so that no reflectance is driven negative there."""

        def median(low, high):
            start, stop = (np.argmin(np.abs(w - self.surface.wl)) for w in (low, high))
            return np.median(rfl[start:stop])

        glint = np.min([median(450, 500), median(1000, 1020)])
        glint = max(eps, min(5.0 - eps, glint))

        reference = np.argmin(np.abs(self.surface.wl - 1050))
        sun = glint / self.fresnel_rf(geom.observer_zenith)[reference]
        sky = self.surface.init[self.idx[0]]

        return rfl - glint, np.array([sky, sun])

    def rho(self, x_surface, geom, rho):
        # The bounds also turn fill values into valid ones
        sky, sun = (np.clip(x_surface[i], *self.surface.bounds[i]) for i in self.idx)
        fresnel = self.fresnel_rf(geom.observer_zenith)

        return rho._replace(
            dir_dir=rho.dir_dir + sun * fresnel, dif_dir=rho.dif_dir + sky * fresnel
        )

    def drho_dx(self, x_surface, geom):
        fresnel = self.fresnel_rf(geom.observer_zenith)

        return np.stack([fresnel, fresnel], axis=1)

    def heuristic_prior_update(self, x_surface, geom, pixel_heuristic_priors):
        """Only the mean of sun glint can be set per pixel."""
        if "SUN_GLINT" not in pixel_heuristic_priors:
            return PriorUpdate()
        idx = self.idx[1:]

        return PriorUpdate(xa=(idx, x_surface[idx]))

    def summarize(self, x_surface, geom):
        sky, sun = x_surface[self.idx]

        return f"Sun Glint: {sun:5.3f}, Sky Glint: {sky:5.3f}"

    def fresnel_rf(self, vza):
        """Fresnel reflectance of unpolarized light for a view zenith in degrees.

        Uses the view zenith as in WASI-2D (Gege, 2014), which applies to radiance.
        Gao and Li (2021) work in irradiance, where the solar zenith applies.
        """
        if vza <= 0.0:
            return np.full(len(self.real_ref_idx), 0.02)

        theta = np.deg2rad(vza)
        # Snell's law
        theta_i = np.arcsin(np.sin(theta) / self.real_ref_idx)

        return 0.5 * np.abs(
            ((np.sin(theta - theta_i) ** 2) / (np.sin(theta + theta_i) ** 2))
            + ((np.tan(theta - theta_i) ** 2) / (np.tan(theta + theta_i) ** 2))
        )
