#! /usr/bin/env python3
#
#  Copyright 2018 California Institute of Technology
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
"""
Predict radiance from surface and atmosphere states: the reverse of algebraic_line
and analytical_line. Every pixel is run through ForwardModel.calc_meas.
"""

import logging
import multiprocessing
import time
from copy import deepcopy

import click
import numpy as np
from spectral.io import envi

from isofit import configs, ray
from isofit.core.common import envi_header
from isofit.core.fileio import initialize_output
from isofit.core.forward import ForwardModel
from isofit.core.geometry import Geometry
from isofit.core.multistate import index_spectra_by_surface, update_config_for_surface

NODATA = -9999.0


def open_image(path: str, writable: bool = False) -> np.memmap:
    """Open an ENVI image as (lines, samples, bands)."""
    return envi.open(envi_header(path)).open_memmap(interleave="bip", writable=writable)


def band_names(path: str) -> list:
    """Get the band names of an ENVI image, empty if it has none."""
    names = envi.open(envi_header(path)).metadata.get("band names", [])
    return [str(name).strip() for name in names]


def map_states(fm: ForwardModel, rfl_file: str, atm_file: str, state_files: list):
    """
    Find which band of which file holds each element of the state vector.

    Bands are matched by name. Reflectance is matched by position if the names don't
    match but the number of bands does.

    Args:
        fm: forward model of one surface class
        rfl_file: surface reflectance file
        atm_file: atmosphere state file
        state_files: files with any other surface (or instrument) states

    Returns:
        dict of {file: (state vector indices, band indices)}
    """
    statevec = [str(name) for name in fm.statevec]
    mapping = {}

    # Reflectance
    idx = list(fm.idx_surf_rfl)
    names = band_names(rfl_file)
    if all(statevec[i] in names for i in idx):
        mapping[rfl_file] = (idx, [names.index(statevec[i]) for i in idx])
    else:
        n_bands = open_image(rfl_file).shape[-1]
        if n_bands != len(idx):
            raise ValueError(
                f"{rfl_file} has {n_bands} bands, but the surface model needs {len(idx)}"
            )
        logging.info("Reflectance band names don't match the model, using band order")
        mapping[rfl_file] = (idx, list(range(n_bands)))

    # Atmosphere
    idx = list(fm.idx_atmosphere)
    names = band_names(atm_file)
    missing = [statevec[i] for i in idx if statevec[i] not in names]
    if missing:
        raise ValueError(f"{atm_file} has no band named {missing}, only {names}")
    mapping[atm_file] = (idx, [names.index(statevec[i]) for i in idx])

    # Everything else
    needed = {statevec[i]: i for i in [*fm.idx_surf_nonrfl, *fm.idx_instrument]}
    for file in state_files:
        names = band_names(file)
        found = [name for name in names if name in needed]
        if found:
            mapping[file] = (
                [needed.pop(name) for name in found],
                [names.index(name) for name in found],
            )

    missing = [name for name, i in needed.items() if i in fm.idx_surf_nonrfl]
    if missing:
        raise ValueError(
            f"{fm.full_config.forward_model.surface.surface_category} needs {missing}. "
            "Pass a file with these band names as a surface state file"
        )
    if needed:
        logging.warning(f"Using the initial value of the config for {list(needed)}")

    return mapping


def forward_line(
    isofit_config: str,
    atm_file: str,
    rfl_file: str,
    output_rdn_file: str,
    surface_state_files: list = (),
    obs_file: str = None,
    loc_file: str = None,
    background_rfl_file: str = None,
    skyview_factor_file: str = None,
    n_cores: int = -1,
    logging_level: str = "INFO",
    log_file: str = None,
) -> None:
    """
    Model the at-sensor radiance of every pixel from its surface and atmosphere state.

    Pixels where any input state is missing (-9999 or not finite)
    are -9999 in the output.

    Args:
        isofit_config: Path to the isofit configuration file
        atm_file: Path to the atmosphere state file, with the state names as band names
        rfl_file: Path to the surface reflectance file
        output_rdn_file: Path to the output radiance file
        surface_state_files: Paths to files with the other surface states, such as
            glint, with the state names as band names. Extra bands are ignored
        obs_file: Path to the observation file. Defaults to the one in the config, if
            it has the same size as the reflectance
        loc_file: Path to the location file. Same default as obs_file
        background_rfl_file: Path to the background reflectance file. Only for configs
            with use_background_rfl
        skyview_factor_file: Path to the sky view factor file
        n_cores: Number of cores to use for parallel processing (-1 for all)
        logging_level: Logging level
        log_file: Path to the log file

    Returns:
        None
    """
    logging.basicConfig(
        format="%(levelname)s:%(asctime)s ||| %(message)s",
        level=logging_level,
        filename=log_file,
        datefmt="%Y-%m-%d,%H:%M:%S",
    )

    if n_cores == -1:
        n_cores = multiprocessing.cpu_count()

    config = configs.create_new_config(isofit_config)

    # Superpixel runs have superpixel files in the config, which don't fit the image
    lines, samples = open_image(rfl_file).shape[:2]
    geometry_files = {"obs_file": obs_file, "loc_file": loc_file}
    for name, file in geometry_files.items():
        if file is None:
            file = getattr(config.input, name)
            if file is None or open_image(file).shape[:2] != (lines, samples):
                raise ValueError(
                    f"The {name} in the config doesn't fit the image, provide {name}"
                )
            geometry_files[name] = str(file)

    surface_state_files = list(surface_state_files)
    optional = [f for f in (background_rfl_file, skyview_factor_file) if f]
    for file in [atm_file, *surface_state_files, *geometry_files.values(), *optional]:
        shape = open_image(file).shape[:2]
        if shape != (lines, samples):
            raise ValueError(
                f"{file} is {shape}, but the reflectance is {(lines, samples)}"
            )

    # Without a surface class file, all pixels are one group
    index_pairs = np.argwhere(np.ones((lines, samples), dtype=bool))
    surface_index = index_spectra_by_surface(
        config,
        index_pairs,
        force_full_res=bool(config.forward_model.surface.base_surface_class_file),
    )

    ray.init(
        ignore_reinit_error=config.implementation.ray_ignore_reinit_error,
        address=config.implementation.ip_head,
        _temp_dir=config.implementation.ray_temp_dir,
        include_dashboard=config.implementation.ray_include_dashboard,
        _redis_password=config.implementation.redis_password,
        num_cpus=n_cores,
    )

    # An already running ray session may have fewer cores, and more workers would wait
    # forever. Debug mode doesn't return any resources
    resources = ray.cluster_resources() or {}
    n_cores = min(n_cores, int(resources.get("CPU", n_cores)))

    start_time = time.time()
    n_modeled = 0
    atmosphere = None
    created = False
    for surface_class, class_pairs in surface_index.items():
        if not len(class_pairs):
            continue

        class_config = update_config_for_surface(deepcopy(config), surface_class)
        fm = ForwardModel(class_config, atmosphere or False)
        atmosphere = fm.atmosphere

        if background_rfl_file and not fm.surface.use_background_rfl:
            raise ValueError(
                "background_rfl_file requires use_background_rfl in config"
            )
        if fm.surface.use_background_rfl and not background_rfl_file:
            logging.warning(
                "The config uses background reflectance but no file was given. "
                "Each pixel is used as its own background"
            )

        mapping = map_states(fm, rfl_file, atm_file, surface_state_files)

        if not created:
            create_output(output_rdn_file, rfl_file, fm, config)
            created = True

        # Whole lines go to one worker, so that no two write to the same line
        n_chunks = n_cores * config.implementation.task_inflation_factor
        chunks = [
            np.flatnonzero(np.isin(class_pairs[:, 0], block))
            for block in np.array_split(np.unique(class_pairs[:, 0]), n_chunks)
        ]
        chunks = [class_pairs[chunk] for chunk in chunks if len(chunk)]

        logging.info(f"Modeling {len(class_pairs)} pixels of {surface_class}")
        wargs = [ray.put(class_config), ray.put(fm)]
        wargs += [
            mapping,
            geometry_files,
            background_rfl_file,
            skyview_factor_file,
            output_rdn_file,
            logging_level,
            log_file,
        ]
        n_workers = min(n_cores, len(chunks))
        workers = ray.util.ActorPool([Worker.remote(*wargs) for _ in range(n_workers)])
        for done in workers.map_unordered(lambda a, b: a.run_pixels.remote(b), chunks):
            n_modeled += done

        # Free the cores for the workers of the next surface class
        del workers, wargs

    if not created:
        raise ValueError("No pixel has a surface class that is in the config")

    total_time = time.time() - start_time
    n_pixels = lines * samples
    if n_modeled < n_pixels:
        logging.warning(
            f"{n_pixels - n_modeled} of {n_pixels} pixels have no data, because a state "
            "is missing or their surface class is not in the config"
        )
    logging.info(
        f"Forward predictions complete. {round(total_time, 2)}s total, "
        f"{round(n_modeled / total_time, 4)} spectra/s, "
        f"{round(n_modeled / total_time / n_cores, 4)} spectra/s/core"
    )


def create_output(
    output_rdn_file: str, rfl_file: str, fm: ForwardModel, config: configs.Config
) -> None:
    """Create the radiance file, filled with the no data value."""
    rfl_meta = envi.open(envi_header(rfl_file)).metadata
    lines, samples = open_image(rfl_file).shape[:2]

    metadata = {
        "data type": 4,
        "file type": "ENVI Standard",
        "byte order": 0,
        "data ignore value": NODATA,
        "wavelength units": "Nanometers",
        "wavelength": fm.instrument.wl_init,
        "fwhm": fm.instrument.fwhm_init,
        "lines": lines,
        "samples": samples,
        "bands": fm.n_meas,
        "interleave": "bil",
        "description": (
            "Modeled at-sensor radiance (uW/nm/sr/cm2) "
            f"(engine={config.forward_model.atmosphere.engine.name}, "
            f"isofit_version={config.implementation.isofit_version})"
        ),
    }
    for key in ("map info", "coordinate system string"):
        if rfl_meta.get(key):
            value = rfl_meta[key]
            if isinstance(value, (list, tuple)):
                value = "{" + ", ".join(map(str, value)) + "}"
            metadata[key] = value

    initialize_output(metadata, output_rdn_file, (lines, fm.n_meas, samples))
    open_image(output_rdn_file, writable=True)[:] = NODATA


@ray.remote(num_cpus=1)
class Worker(object):
    def __init__(
        self,
        config: configs.Config,
        fm: ForwardModel,
        mapping: dict,
        geometry_files: dict,
        background_rfl_file: str,
        skyview_factor_file: str,
        output_rdn_file: str,
        logging_level: str,
        log_file: str,
    ):
        """
        Worker class to model a subset of pixels.

        Args:
            config: isofit config, updated for the surface class
            fm: isofit forward model of the surface class
            mapping: state vector and band indices by file, see map_states
            geometry_files: dict with obs_file and loc_file
            background_rfl_file: background reflectance file, or None
            skyview_factor_file: sky view factor file, or None
            output_rdn_file: radiance file to write to
            logging_level: output logging level
            log_file: output logging file
        """
        logging.basicConfig(
            format="%(levelname)s:%(asctime)s ||| %(message)s",
            level=logging_level,
            filename=log_file,
            datefmt="%Y-%m-%d,%H:%M:%S",
        )
        self.config = config
        self.fm = fm
        self.coszen = fm.atmosphere.coszen
        self.output_rdn_file = output_rdn_file

        self.states = [
            (open_image(file), idx, bands) for file, (idx, bands) in mapping.items()
        ]
        self.obs = open_image(geometry_files["obs_file"])
        self.loc = open_image(geometry_files["loc_file"])
        self.bg_rfl = open_image(background_rfl_file) if background_rfl_file else None
        self.svf = open_image(skyview_factor_file) if skyview_factor_file else None

    def run_pixels(self, index_pairs: np.ndarray) -> int:
        """
        Model the radiance of a set of pixels and write it to the output file.

        Args:
            index_pairs: (line, sample) of each pixel

        Returns:
            number of pixels that were modeled
        """
        output = open_image(self.output_rdn_file, writable=True)

        n_modeled = 0
        for r, c in index_pairs:
            x = self.fm.init.astype(float)
            for image, idx, bands in self.states:
                x[idx] = image[r, c][bands]

            bg_rfl = None
            if self.bg_rfl is not None:
                bg_rfl = np.array(self.bg_rfl[r, c], dtype=float)

            inputs = x if bg_rfl is None else np.concatenate((x, bg_rfl))
            if not np.all(np.isfinite(inputs)) or np.any(inputs == NODATA):
                continue

            geom = Geometry(
                obs=self.obs[r, c],
                loc=self.loc[r, c],
                bg_rfl=bg_rfl,
                svf=float(self.svf[r, c, 0]) if self.svf is not None else 1,
                coszen=self.coszen,
                full_config=self.config,
            )
            output[r, c] = self.fm.calc_meas(x, geom)
            n_modeled += 1

        output.flush()

        return n_modeled


@click.command(name="forward_line")
@click.argument("isofit_config")
@click.argument("atm_file")
@click.argument("rfl_file")
@click.argument("output_rdn_file")
@click.option(
    "--surface_state_files",
    "-ss",
    multiple=True,
    help="file with other surface states, such as glint (repeat for several files)",
)
@click.option("--obs_file", help="observation file (default: from config)")
@click.option("--loc_file", help="location file (default: from config)")
@click.option("--background_rfl_file", help="background reflectance file")
@click.option("--skyview_factor_file", help="sky view factor file")
@click.option(
    "--n_cores",
    type=int,
    default=-1,
    help="number of cores to use for parallel processing (default: all available cores)",
)
@click.option("--logging_level", help="logging level", type=str, default="INFO")
@click.option("--log_file", help="logging file", type=str, default=None)
def cli(**kwargs):
    """Predict radiance from surface and atmosphere states"""

    click.echo("Running forward line")

    forward_line(**kwargs)

    click.echo("Done")


if __name__ == "__main__":
    raise NotImplementedError(
        "forward_line.py is not called directly.  Run as:\n isofit forward_line [ARGS]"
    )
