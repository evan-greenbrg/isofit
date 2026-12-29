#! /usr/bin/env python3
#
#  Copyright 2019 California Institute of Technology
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
# Author: Philip G. Brodrick, philip.brodrick@jpl.nasa.gov
#
import logging

import click
import numpy as np
from scipy.signal import oaconvolve
from spectral.io import envi

from isofit import configs
from isofit.core.common import envi_header
from isofit.core.fileio import initialize_output
from isofit.core.forward import ForwardModel
from isofit.core.multistate import update_config_for_surface
from isofit.core.units import km_to_m, m_to_km
from isofit.utils.algebraic_line import algebraic_line


def approx_pixel_size(loc, nodata_value=-9999):
    """Average, approximate pixel size assuming planar locally (units in m)."""
    R = 6371000.0

    valid_pixels = np.logical_not(np.any(loc == nodata_value, axis=2))

    # determine if lat/lon or N/E
    sample_coords = loc[np.where(np.all(loc != nodata_value, axis=-1))]
    is_lat_lon = np.nanmax(np.abs(sample_coords[0, :2])) <= 180

    if is_lat_lon:
        lon = np.radians(loc[..., 0])
        lat = np.radians(loc[..., 1])

        dx = R * np.sqrt(
            (lat[:, 1:] - lat[:, :-1]) ** 2
            + (np.cos(lat[:, :-1]) * (lon[:, 1:] - lon[:, :-1])) ** 2
        )
        dy = R * np.sqrt(
            (lat[1:, :] - lat[:-1, :]) ** 2
            + (np.cos(lat[:-1, :]) * (lon[1:, :] - lon[:-1, :])) ** 2
        )
    else:
        dx = np.sqrt(np.sum(np.diff(loc[..., :2], axis=1) ** 2, axis=-1))
        dy = np.sqrt(np.sum(np.diff(loc[..., :2], axis=0) ** 2, axis=-1))

    # Mask pixels before taking nanmean
    dx[~valid_pixels[:, 1:] | ~valid_pixels[:, :-1]] = np.nan
    dy[~valid_pixels[1:, :] | ~valid_pixels[:-1, :]] = np.nan

    pix_size = 0.5 * (np.nanmean(dx) + np.nanmean(dy))

    return pix_size


def get_adjacency_range(sensor_alt_asl, ground_alt_asl, R_sat=1.0, min_range=0.2):
    """Estimate adjacency range based on Richter et al. (2011)."""
    # for satellite case
    if sensor_alt_asl > 95.0:
        r = R_sat
    # for airborne case
    else:
        z_rel = sensor_alt_asl - ground_alt_asl
        R1 = R_sat * (1 - np.exp(-z_rel / 8))
        R2 = R_sat * (1 - np.exp(-ground_alt_asl / 8))
        r = R1 - R2

    if r < min_range:
        r = min_range

    if r > R_sat:
        r = R_sat

    return r


# Coefficients of the 6S environment functions (ENVIRO.f) for aerosol (AER) and
# molecules (RAY), by sensor height above ground [km]
# fmt: off
ENV_HEIGHT = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 60]
ENV_AER_C1 = [0.239, 0.396, 0.588, 0.626, 0.612, 0.505, 0.454, 0.448, 0.444, 0.445, 0.444, 0.448, 0.448, 0.448, 0.448, 0.448]
ENV_AER_K1 = [1.40, 1.20, 1.02, 0.86, 0.74, 0.56, 0.46, 0.42, 0.38, 0.34, 0.30, 0.28, 0.27, 0.27, 0.27, 0.27]
ENV_AER_K2 = [9.17, 6.26, 5.48, 5.16, 4.74, 3.65, 3.24, 3.15, 3.07, 2.97, 2.88, 2.83, 2.83, 2.83, 2.83, 2.83]
ENV_RAY_C1 = [0.730, 0.710, 0.656, 0.606, 0.560, 0.516, 0.473, 0.433, 0.395, 0.323, 0.258, 0.209, 0.171, 0.142, 0.122, 0.070]
ENV_RAY_K1 = [2.8, 1.51, 0.845, 0.634, 0.524, 0.465, 0.429, 0.405, 0.390, 0.386, 0.409, 0.445, 0.488, 0.545, 0.608, 0.868]
# fmt: on


def aerosol_environment(r, height):
    """6S environment function for aerosol, nadir view."""
    c1, k1, k2 = (
        np.interp(height, ENV_HEIGHT, c) for c in (ENV_AER_C1, ENV_AER_K1, ENV_AER_K2)
    )
    return 1 - c1 * np.exp(-k1 * r) - (1 - c1) * np.exp(-k2 * r)


def rayleigh_environment(r, height):
    """6S environment function for molecules, nadir view."""
    c1, k1 = (np.interp(height, ENV_HEIGHT, c) for c in (ENV_RAY_C1, ENV_RAY_K1))
    if height >= 60:
        k1 = 1.1  # 6S has separate values for satellites
    return 1 - c1 * np.exp(-k1 * r) - (1 - c1) * np.exp(-0.08 * r)


# Available kernels. Each is an environment function F(r, height): the share of the
# adjacency signal that comes from within r [km] of the target, for a sensor height
# above ground [km]. To add a kernel, write its F and add it here.
# "square" (uniform window), "exponential" (F = 1 - exp(-r / scale)) and "6s" (aerosol
# and molecules, mixed by wavelength) are handled in adjacency_kernels.
ENVIRONMENTS = {
    "6s_aerosol": aerosol_environment,
    "6s_rayleigh": rayleigh_environment,
}
KERNELS = ["square", "exponential", "6s", *ENVIRONMENTS]
DEFAULT_KERNEL = "6s_aerosol"


def square_kernel(pixel_size, sensor_alt_asl, ground_alt_asl):
    """Uniform window, with the adjacency range as half its width."""
    adj_range = get_adjacency_range(sensor_alt_asl, ground_alt_asl)
    n = int(np.ceil(2 * adj_range / pixel_size + 1))
    half = n // 2
    kernel = np.zeros((2 * half + 1, 2 * half + 1))
    kernel[2 * half - n + 1 :, 2 * half - n + 1 :] = 1 / n**2

    return kernel


def radial_kernel(environment, pixel_size, height, shape, coverage=0.99, nsub=8):
    """Weight of each pixel around the target, from an environment function.

    Args:
        environment: function F(r, height), see ENVIRONMENTS
        pixel_size: pixel size [km]
        height: sensor height above ground [km]
        shape: image (rows, cols), which limits the size of the kernel
        coverage: share of the adjacency signal to keep, sets the kernel radius
        nsub: samples per pixel side, used to integrate over each pixel

    Returns:
        kernel: 2D weights that sum to 1
    """
    r = np.linspace(0, 100, 100001)
    radius = r[np.argmax(environment(r, height) >= coverage)] or r[-1]
    n_row, n_col = (min(int(np.ceil(radius / pixel_size)), n - 1) for n in shape)

    # Weight per area is dF/dr / (2 pi r). Integrate it over the pixels of one quadrant
    step = 1e-3 * pixel_size
    offsets = (np.arange(nsub) + 0.5) / nsub - 0.5
    quadrant = np.zeros((n_row + 1, n_col + 1))
    for dy in offsets:
        for dx in offsets:
            y = (np.arange(n_row + 1) + dy) * pixel_size
            x = (np.arange(n_col + 1) + dx) * pixel_size
            r = np.hypot(y[:, None], x[None, :])
            dF = environment(r + step, height) - environment(r - step, height)
            quadrant += np.where(r <= radius, dF / (2 * step) / (2 * np.pi * r), 0)
    quadrant *= (pixel_size / nsub) ** 2

    # The density may be infinite at r = 0, so average F along the center pixel's edge
    theta = (np.arange(1000) + 0.5) / 1000 * np.pi / 4
    edge = pixel_size / 2 / np.cos(theta)
    quadrant[0, 0] = np.mean(environment(edge, height))

    # Mirror the quadrant
    row = np.abs(np.arange(-n_row, n_row + 1))
    col = np.abs(np.arange(-n_col, n_col + 1))
    kernel = quadrant[np.ix_(row, col)]

    return kernel / kernel.sum()


def aerosol_fraction(wl, sensor_alt_asl, ground_alt_asl, aot550):
    """Share of the upward diffuse transmittance that is due to aerosol, which is
    how 6S mixes its two environment functions. Approximate, for a nadir view.

    Args:
        wl: wavelengths [nm]
        sensor_alt_asl: sensor altitude [km]
        ground_alt_asl: ground altitude [km]
        aot550: aerosol optical depth at 550 nm, of the full column
    """
    um = np.asarray(wl) / 1000
    height = sensor_alt_asl - ground_alt_asl

    # Optical depth below the sensor. Molecules: Hansen and Travis (1974).
    # Scale heights: 8 km for molecules, 2 km for aerosol as in 6S
    tau_ray = 0.008569 * um**-4 * (1 + 0.0113 * um**-2 + 0.00013 * um**-4)
    tau_ray *= np.exp(-ground_alt_asl / 8) * (1 - np.exp(-height / 8))
    tau_aer = aot550 * (um / 0.55) ** -1.2 * (1 - np.exp(-height / 2))

    # Diffuse = total - direct. Molecules: two-stream. Aerosol: 80% of the light
    # it takes out of the beam is assumed to be scattered forward
    dif_ray = (5 / 3 - np.exp(-tau_ray) / 3) / (4 / 3 + tau_ray) - np.exp(-tau_ray)
    dif_aer = np.exp(-0.2 * tau_aer) - np.exp(-tau_aer)

    return dif_aer / (dif_aer + dif_ray)


def adjacency_kernels(
    name,
    pixel_size,
    sensor_alt_asl,
    ground_alt_asl,
    shape,
    wl,
    aot550=0.1,
    scale=None,
):
    """Get the kernels to average the surroundings with, and their share by wavelength.

    Args:
        name: one of KERNELS
        pixel_size: pixel size [km]
        sensor_alt_asl: sensor altitude [km]
        ground_alt_asl: ground altitude [km]
        shape: image (rows, cols)
        wl: wavelengths [nm]
        aot550: aerosol optical depth at 550 nm, only used by "6s"
        scale: distance [km] within which 63% of the signal comes from, only used by
            "exponential". Default is the adjacency range that "square" uses

    Returns:
        list of (kernel, share), with one share per wavelength
    """
    height = sensor_alt_asl - ground_alt_asl
    ones = np.ones(len(wl))

    if name == "square":
        return [(square_kernel(pixel_size, sensor_alt_asl, ground_alt_asl), ones)]

    if name == "exponential":
        if scale is None:
            scale = get_adjacency_range(sensor_alt_asl, ground_alt_asl)
        parts = [(lambda r, height: 1 - np.exp(-r / scale), ones)]
    elif name == "6s":
        aerosol = aerosol_fraction(wl, sensor_alt_asl, ground_alt_asl, aot550)
        parts = [(aerosol_environment, aerosol), (rayleigh_environment, 1 - aerosol)]
    elif name in ENVIRONMENTS:
        parts = [(ENVIRONMENTS[name], ones)]
    else:
        raise ValueError(f"Unknown adjacency kernel {name}, use one of {KERNELS}")

    return [
        (radial_kernel(environment, pixel_size, height, shape), share)
        for environment, share in parts
    ]


def smooth_background(rfl, kernels, nodata_value=-9999):
    """Weighted average around each pixel, in place. Pixels without data and pixels
    outside the image get no weight, and the other weights are scaled up instead.

    Args:
        rfl: reflectance (rows, cols, bands)
        kernels: list of (kernel, share), see adjacency_kernels
        nodata_value: value of pixels without data
    """
    last_valid = None
    for b in range(rfl.shape[-1]):
        band = np.array(rfl[..., b], dtype=np.float32)
        valid = np.isfinite(band) & (band != nodata_value)
        filled = np.where(valid, band, 0)

        if last_valid is None or not np.array_equal(valid, last_valid):
            weights = [
                oaconvolve(valid.astype(np.float32), k.astype(np.float32), mode="same")
                for k, _ in kernels
            ]
            last_valid = valid

        average = np.zeros_like(band)
        for (kernel, share), weight in zip(kernels, weights):
            total = oaconvolve(filled, kernel.astype(np.float32), mode="same")
            average += share[b] * total / np.maximum(weight, 1e-6)
        rfl[..., b] = np.where(valid, average, nodata_value)


def background_reflectance(
    input_radiance,
    input_loc,
    input_obs,
    config_path,
    lbl_path,
    atm_path,
    bgrfl_path,
    subs_state_path,
    mean_altitude_km,
    mean_elevation_km,
    pixel_size=None,
    smoothing_sigma=[2],
    n_cores=1,
    logging_level="INFO",
    log_file=None,
    use_slic_rfls=True,
    nodata_value=-9999,
    adjacency_kernel=DEFAULT_KERNEL,
    adjacency_aot=0.1,
    adjacency_scale=None,
):
    """Aggregates background reflectance term from the presolve."""

    conf = configs.create_new_config(config_path)

    # If using multisurface, we grab the first surface from the list
    # TODO this is the only instance of this, but perhaps a config method
    # could help catch this for other future cases.
    if not conf.forward_model.surface.surface_category:
        conf = update_config_for_surface(
            conf, list(conf.forward_model.surface.Surfaces.keys())[0]
        )

    fm = ForwardModel(conf)
    wl = fm.surface.wl

    # Estimate pixel size in km (approx. based on loc file) and the adjacency kernel
    loc = envi.open(envi_header(input_loc), input_loc).open_memmap()
    rows, cols, _ = loc.shape
    if pixel_size is None:
        pixel_size = m_to_km(approx_pixel_size(loc=loc, nodata_value=nodata_value))
    kernels = adjacency_kernels(
        adjacency_kernel,
        pixel_size=pixel_size,
        sensor_alt_asl=mean_altitude_km,
        ground_alt_asl=mean_elevation_km,
        shape=(rows, cols),
        wl=wl,
        aot550=adjacency_aot,
        scale=adjacency_scale,
    )
    logging.info(
        f"For background reflectance assuming pixel size of {km_to_m(pixel_size):.2f} m "
        f"and the {adjacency_kernel} adjacency kernel."
    )

    # Calls algebraic line using presolve config
    if not use_slic_rfls:
        algebraic_line(
            rdn_file=input_radiance,
            loc_file=input_loc,
            obs_file=input_obs,
            isofit_config=config_path,
            segmentation_file=lbl_path,
            isofit_dir=None,
            atm_file=atm_path,
            atm_sigma=smoothing_sigma,
            output_rfl_file=bgrfl_path,
            n_cores=n_cores,
            logging_level=logging_level,
            log_file=log_file,
        )
        bg_rfl = envi.open(envi_header(bgrfl_path), bgrfl_path).open_memmap(
            interleave="bip", writable=True
        )

    # else, falls back to weighting the superpixel rfl directly
    else:
        rfl_output = initialize_output(
            output_metadata={
                "data type": 4,
                "file type": "ENVI Standard",
                "byte order": 0,
                "no data value": nodata_value,
                "wavelength units": "Nanometers",
                "wavelength": wl,
                "lines": rows,
                "samples": cols,
                "interleave": "bip",
            },
            outpath=bgrfl_path,
            out_shape=(rows, cols, len(wl)),
            bands=f"{len(wl)}",
            description="Background reflectance for each pixel used in OE inversion",
        )
        labels = envi.open(envi_header(lbl_path), lbl_path).load().squeeze().astype(int)
        subs_state = envi.open(envi_header(subs_state_path), subs_state_path).load()
        bg_rfl = envi.open(envi_header(rfl_output), rfl_output).open_memmap(
            interleave="bip", writable=True
        )
        rfl_samples = subs_state[:, 0, fm.idx_surf_rfl]
        bg_rfl[:, :, :] = np.squeeze(rfl_samples[labels, :])
        bg_rfl[labels == 0] = nodata_value  # label 0 is no data

    # Average the surroundings
    smooth_background(bg_rfl, kernels, nodata_value)

    del bg_rfl, loc

    return


@click.command(name="background_rfl")
@click.argument("input_radiance")
@click.argument("input_loc")
@click.argument("input_obs")
@click.argument("config_path")
@click.argument("lbl_path")
@click.argument("atm_path")
@click.argument("bgrfl_path")
@click.argument("subs_state_path")
@click.argument("mean_altitude_km", type=float)
@click.argument("mean_elevation_km", type=float)
@click.option("--pixel_size", type=float)
@click.option(
    "--atm_sigma",
    "-as",
    "smoothing_sigma",
    type=float,
    multiple=True,
    default=[2],
    help="smoothing sigma for atmospheric interpolation",
)
@click.option(
    "--n_cores",
    type=int,
    default=-1,
    help="number of cores to use for parallel processing (default: all available cores)",
)
@click.option("--logging_level", help="logging level", type=str, default="INFO")
@click.option("--log_file", help="logging file", type=str, default=None)
@click.option(
    "--use_slic_rfls",
    help="strategy for base reflectance cube",
    is_flag=True,
    default=True,
)
@click.option(
    "--nodata_value", help="expected no-data value", type=int, default=-9999.0
)
@click.option(
    "--adjacency_kernel",
    help="how to weight the surroundings",
    type=click.Choice(KERNELS),
    default=DEFAULT_KERNEL,
)
@click.option(
    "--adjacency_aot",
    help="aerosol optical depth at 550 nm, only used by the 6s kernel",
    type=click.FloatRange(min=0),
    default=0.1,
)
@click.option(
    "--adjacency_scale",
    help="scale [km] of the exponential kernel (default: adjacency range)",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
)
def cli(**kwargs):
    """Calculate the background reflectance cube"""
    background_reflectance(**kwargs)
