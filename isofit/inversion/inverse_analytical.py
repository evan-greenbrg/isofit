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
# Author: David R Thompson, david.r.thompson@jpl.nasa.gov
from __future__ import annotations

import logging

import numpy as np
from scipy.linalg.blas import dsymv
from scipy.linalg.lapack import dpotrf, dpotri


def map_solve(L, P, prprod, Sa_inv, y, iv_idx):
    P_tilde = ((L.T @ P) @ L).T
    P_rcond = Sa_inv[iv_idx, :][:, iv_idx] + P_tilde

    LI_rcond = dpotrf(P_rcond)[0]
    C_rcond = dpotri(LI_rcond)[0]

    xk = dsymv(
        1,
        C_rcond,
        (L.T @ dsymv(1, P, y, lower=1) + prprod[iv_idx]),
    )

    return xk, C_rcond


def map_solve_constrained(
    L: np.ndarray,
    iv_idx: np.ndarray,
    Sa_inv: np.ndarray,
    P: np.ndarray,
    y: np.ndarray,
    prprod: np.ndarray,
    bounds: np.ndarray,
    max_iter: int = 200,
    max_stalled: int = 10,
    tol: float = 1e-6,
):
    """MAP solution within bounds, by block principal pivoting.

    Elements outside their bounds are pinned to them, and pinned elements are
    released if that improves the fit, until neither applies. If this stops making
    progress, elements change one at a time, which can't cycle. tol is in units of
    each element's conditional standard deviation.
    """
    n = len(iv_idx)
    low, high = bounds.T
    M = (L.T @ P) @ L + Sa_inv[np.ix_(iv_idx, iv_idx)]
    b = L.T @ (P @ y) + prprod[iv_idx]
    scale = np.sqrt(np.diag(M))

    # -1 pinned to the lower bound, 1 to the upper bound, 0 free
    side = np.zeros(n, dtype=int)
    fewest, stalled = n + 1, 0
    for _ in range(max_iter):
        free = side == 0
        xk = np.where(side < 0, low, high)
        C_free = np.zeros((0, 0))
        if free.any():
            C_free = dpotri(dpotrf(M[np.ix_(free, free)])[0])[0]
            rhs = b[free] - M[np.ix_(free, ~free)] @ xk[~free]
            xk[free] = dsymv(1, C_free, rhs)

        # Positive where the cost falls as the element decreases
        gradient = (M @ xk - b) / scale
        too_low = free & ((low - xk) * scale > tol)
        too_high = free & ((xk - high) * scale > tol)
        release = ((side < 0) & (gradient < -tol)) | ((side > 0) & (gradient > tol))
        change = np.where(too_low | too_high | release)[0]
        if not len(change):
            break

        if len(change) < fewest:
            fewest, stalled = len(change), 0
        else:
            stalled += 1
            if stalled > max_stalled:
                change = change[-1:]
        new_side = too_high.astype(int) - too_low.astype(int)
        side[change] = new_side[change]
    else:
        logging.warning("Bounded solution did not converge, clipping to the bounds")

    C_rcond = np.zeros((n, n))
    C_rcond[np.ix_(free, free)] = C_free
    # Set the posterior uncertainty to prior variance in the fixed cases
    fixed_mask = ~free
    C_rcond[fixed_mask, fixed_mask] = (
        1.0 / Sa_inv[iv_idx[fixed_mask], iv_idx[fixed_mask]]
    )

    return np.clip(xk, low, high), C_rcond, fixed_mask


def invert_analytical(
    fm: ForwardModel,
    winidx: np.array,
    meas: np.array,
    geom: Geometry,
    x0: np.array,
    sub_state,
    num_iter: int = 1,
    diag_uncert: bool = True,
    outside_ret_const: float = -0.01,
    enforce_bounds: bool = False,
):
    """Perform an analytical estimate of the conditional MAP estimate for
    a fixed atmosphere.  Based on the "Inner loop" from Susiluoto et al. (2025).
    doi: https://doi.org/10.3390/rs17223719

    Args:
        fm: isofit forward model
        winidx: indices of surface components of state vector (to be solved)
        meas: a one-D numpy vector of radiance in uW/nm/sr/cm2
        geom: geometry object corresponding to given measurement
        x0: the initialization state including surface from the superpixel
            and the atm from the smoothed atmosphere.
        num_iter: number of interactions to run through
        diag_uncert: flag indicating whether to diagonalize the uncertainty
        outside_ret_const:
        enforce_bounds: keep every surface element within its bounds

    Returns:
        x: MAP estimate of the mean
        S: diagonal conditional posterior covariance estimate
    """
    x = x0.copy()
    x_surface, x_atmosphere, x_instrument = fm.unpack(x)

    # The first guess sets the surface prior for every iteration
    geom.x_surf_init = x_surface.copy()

    # Get all the surface quantities for the super pixel
    sub_surface, sub_atmosphere, sub_instrument = fm.unpack(sub_state)

    # Surface reflectance at the wl resolution of fm.RT
    rho_dif_dif = fm.calc_rho(sub_surface, geom).dif_dif
    # The background stays that of the superpixel. With elements that change the
    # background, geom has to keep the original
    if not len(fm.surface.idx_background):
        geom.bg_rfl = rho_dif_dif

    # Get all the atmosphere quantities
    r, L_tot, L_dir_dir, L_dif_dir, L_dir_dif, L_dif_dif = (
        fm.calc_atmosphere_quantities(x_atmosphere, geom, rho_dif_dif=rho_dif_dif)
    )

    # Path radiance and spherical albedo
    L_atm = fm.atmosphere.get_L_atm(x_atmosphere, geom)
    s_alb = r["sphalb"]

    # Estimation of background radiance (background terms assumed rho_dir_dif ~= rho_dif_dif)
    L_bg = fm.calc_rdn_bgrfl(
        rho_dir_dif=rho_dif_dif,
        rho_dif_dif=rho_dif_dif,
        L_dir_dif=L_dir_dif,
        L_dif_dif=L_dif_dif,
        L_tot=L_tot,
        s_alb=s_alb,
    )

    # Get superpixel EOF shift if used
    eof_offset = fm.eof_offset(sub_instrument)

    # Get the inversion indices; Include glint indices if applicable
    full_idx = np.concatenate((winidx, fm.idx_surf_nonrfl), axis=0)
    outside_ret_windows = np.ones(len(fm.idx_surface), dtype=bool)
    outside_ret_windows[full_idx] = False
    outside_ret_windows = np.where(outside_ret_windows)[0]
    iv_idx = fm.surface.analytical_iv_idx

    # The H matrix does not change as a function of x-vector
    H = fm.surface.analytical_model(
        L_tot=L_tot,
        geom=geom,
        rho_dif_dif=rho_dif_dif,
        s_alb=s_alb,
        L_dir_dir=L_dir_dir,
        L_dir_dif=L_dir_dif,
        L_dif_dir=L_dif_dir,
        L_dif_dif=L_dif_dif,
    )
    # L_bg holds the superpixel's background, so elements that change the
    # background enter as a difference from the superpixel's values
    idx_bg = fm.surface.idx_background
    if len(idx_bg):
        L_target = np.delete(H, idx_bg, axis=1) @ np.delete(x_surface, idx_bg)
        H[:, idx_bg] += fm.dterrain_dsurface(
            rdn_reflected=L_target + L_bg,
            rho_dif_dif=rho_dif_dif,
            drho_dif_dif=fm.surface.drfl_dsurface(x_surface, geom)[:, idx_bg],
            geom=geom,
        )
        L_bg = L_bg - H[:, idx_bg] @ sub_surface[idx_bg]

    # Sample just the wavelengths and states of interest
    L = H[winidx, :][:, iv_idx]

    trajectory = np.zeros((num_iter + 1, len(x)))
    trajectory[0, :] = x

    bounds = np.array(fm.surface.bounds)[iv_idx]
    y = meas[winidx] - L_atm[winidx] - eof_offset[winidx] - L_bg[winidx]
    for n in range(num_iter):

        # Measurement uncertainty
        Seps = fm.Seps(x, meas, geom)[winidx, :][:, winidx]

        # Prior mean and covariance
        Sa, Sa_inv, Sa_inv_sqrt = fm.Sa(x, geom)
        Sa_inv = Sa_inv[fm.idx_surface, :][:, fm.idx_surface]

        xa_full = fm.xa(x, geom)
        xa_surface = xa_full[fm.idx_surface]

        # Save the product of the prior covariance and mean
        prprod = Sa_inv @ xa_surface

        x_surface, x_atmosphere, x_instrument = fm.unpack(x)

        C = dpotrf(Seps, 1)[0]
        P = dpotri(C, 1)[0]
        # dpotri only fills the lower triangle
        P = np.tril(P) + np.tril(P, -1).T

        if enforce_bounds:
            xk, C_rcond, _ = map_solve_constrained(
                L, iv_idx, Sa_inv, P, y, prprod, bounds
            )
        else:
            xk, C_rcond = map_solve(L, P, prprod, Sa_inv, y, iv_idx)

        # Save trajectory step:
        x_surface[iv_idx] = xk
        if outside_ret_const is None:
            x_surface[outside_ret_windows] = xa_surface[outside_ret_windows]
        else:
            x_surface[outside_ret_windows] = outside_ret_const

        x[fm.idx_surface] = x_surface
        trajectory[n + 1, :] = x

    if diag_uncert:
        if len(C_rcond):
            full_unc = np.ones(len(x))
            full_unc[iv_idx] = np.sqrt(np.diag(C_rcond))
        else:
            full_unc = np.ones(len(x))
            full_unc[iv_idx] = [-9999 for i in x[iv_idx]]

        return trajectory, full_unc
    else:
        return trajectory, C_rcond
