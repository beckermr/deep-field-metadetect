"""Combine per-band Gaussian weighted moments across bands.

All functions take per-band quantities stacked along a leading band axis.
"""

import jax
import jax.numpy as jnp

from deep_field_metadetect.gaussmom.gaussmom import (
    GaussMom,
    get_weighted_moments_stats,
)
from deep_field_metadetect.gaussmom.gaussmom_core import (
    GaussMomData,
    dfmd_obs_to_gaussmom_obs,
)
from deep_field_metadetect.jaxify.jax_dfmd_defaults import (
    MF_IND,
    NONPOS_FLUX,
    NONPOS_VAR,
    ZERO_WEIGHTS,
)


def get_band_weight(weight):
    """Per-band averaging weight: median of the positive inverse-variance pixels.

    Matches ``res["wgt"]`` in ``metadetect.fitting._fit_obs``.

    Parameters
    ----------
    weight : jnp.ndarray
        The weight (inverse variance) map of the stamp.

    Returns
    -------
    wgt : jnp.ndarray
        The median of ``weight[weight > 0]``, or 0 if no pixel has positive weight.
    flags : jnp.ndarray
        ``ZERO_WEIGHTS`` if no pixel has positive weight, else 0.
    """
    med = jnp.nanmedian(jnp.where(weight > 0, weight, jnp.nan))
    wgt = jnp.where(jnp.isnan(med), 0.0, med)
    flags = jnp.where(wgt > 0, 0, ZERO_WEIGHTS).astype(jnp.int32)
    return wgt, flags


@jax.jit
def jax_measure_band_moments(obs, fwhm=1.2):
    """Measure Gaussian weighted moments of one band for band combination.

    Parameters
    ----------
    obs : DFMdetObservation
        The (sub-)observation of a single detection in one band.
    fwhm : float, optional
        The FWHM of the Gaussian weight. Default is 1.2.

    Returns
    -------
    res : GaussMomData
        The raw per-band moments result.
    wgt : jnp.ndarray
        Band averaging weight, the median of the positive weight-map pixels.
    flags : jnp.ndarray
        Basic per-band failure flags (``ZERO_WEIGHTS`` if all weights are zero).
    """
    res = GaussMom(fwhm).go(dfmd_obs_to_gaussmom_obs(obs))
    wgt, flags = get_band_weight(obs.weight)
    return res, wgt, flags


def _safe(x):
    return jnp.where(x == 0, 1.0, x)


@jax.jit
def _sum_bands_wavg(
    *, all_res, all_wgts, all_flags, all_is_shear_band, all_wgt_res=None
):
    """A function to sum all of the moments across different bands for combined moments
    estimates.

    Port of ``metadetect.fitting._sum_bands_wavg``. The per-band inputs are
    stacked along a leading band axis instead of being lists, so a band can not
    be missing (``None``) and the per-band ``if`` statements become masks.

    This function sums the moments together using the entires from `all_wgts`.

        raw_mom = \\sum_i all_wgts[i] * all_res.sums[i]

    If `all_wgt_res` is given, then the weights are adjust to include the ratio of the
    flux moments between `all_wgt_res` and `all_res`:

        all_wgts[i] -> all_wgts[i] * all_wgt_res.sums[i][5] / all_res.sums[i][5]

    If `sums_norm` is finite, then the moments `sums` are divided by this
    normalization before being averaged.

    The fluxes are summed without any additional weighting beyond the entires in
    `all_wgts`

        flux = \\sum_i all_wgts[i] * all_res.sums[i][5]

    Similar sums are carried out for the the moments covariance and the flux variance
    with the approprtiate weights squared.

    Parameters
    ----------
    all_res : GaussMomData
        The moments fit results from each band, stacked along a leading band axis.
    all_wgts : jnp.ndarray, shape (nband,)
        The total weight for each band.
    all_flags : jnp.ndarray, shape (nband,)
        Ints indicating if any of the input bands are flagged for some reason.
        These flags are ORed into the final_flags outputs.
    all_is_shear_band : jnp.ndarray of bool, shape (nband,)
        Bools indicating if a given band is to be summed into the outputs and
        thus used for shear.
    all_wgt_res : GaussMomData, optional
        If not None, then additional weighting by the flux moment ratio of
        `all_wgt_res.sums[i][5] / all_res.sums[i][5]` is applied to the weighting
        for the moments sums. This field is used to weight the PSF moment sums by
        the fluxes of the objects so that the band-averaged sizes of stars match the
        band-averaged PSF size.

    Returns
    -------
    res : dict
        A dictionary with the following keys:

            raw_mom : jnp.ndarray
                The array of summed moments. You need to divide by `wgt_sum` to
                normalize the moments properly.
            raw_mom_cov : jnp.ndarray
                The covariance of the summed moments. You need to divide by
                `wgt_sum**2` to normalize the moments properly.
            wgt_sum : float
                The sum of the weights used in the moments sum. To get final moments,
                divide `raw_mom` by `wgt_sum` and `raw_mom_cov` by `wgt_sum**2`.
            final_flags : int
                A final set of bit flags for the summed moments. This field marks
                zero weights. It is also ORed with all of the input `all_flags`
                entires.
            used_shear_bands : jnp.ndarray of bool
                Which bands were used for shear.
            flux : float
                The total flux. You must divide by `wgt_sum` to get the output
                flux.
            flux_var : float
                The variance in the total flux. You must divide by `wgt_sum**2`
                to get the output flux variance.
    """
    issb = jnp.asarray(all_is_shear_band, dtype=bool)

    # the input flags mark very basic failures and are ORed across all bands
    # these are things like missing and or all zero-weight data, edges, etc.
    final_flags = jnp.bitwise_or.reduce(
        jnp.where(issb, all_flags.astype(jnp.int32), 0), axis=0
    )

    res_mom = all_res.sums
    res_mom_cov = all_res.sums_cov
    res_norm = all_res.sums_norm
    res_norm_ok = jnp.isfinite(res_norm)

    mom_norm = jnp.where(res_norm_ok, res_norm, 1.0)

    if all_wgt_res is not None:
        wgt_res_mom = all_wgt_res.sums
        wgt_res_norm = all_wgt_res.sums_norm
        norms_ok = res_norm_ok & jnp.isfinite(wgt_res_norm)

        flux_mom_ratio = jnp.where(
            norms_ok,
            jnp.where(
                wgt_res_norm == 0,
                1.0,
                wgt_res_mom[:, MF_IND]
                / _safe(wgt_res_norm)
                / _safe(res_mom[:, MF_IND])
                * res_norm,
            ),
            wgt_res_mom[:, MF_IND] / _safe(res_mom[:, MF_IND]),
        )
        flux_mom_ratio = jnp.where(res_mom[:, MF_IND] != 0, flux_mom_ratio, 1.0)

        zero_wgts = (res_mom[:, MF_IND] == 0) | (norms_ok & (wgt_res_norm == 0))
        final_flags |= jnp.where(jnp.any(issb & zero_wgts), ZERO_WEIGHTS, 0)
    else:
        # we do not flag zero weight here since there is no flux weighting
        flux_mom_ratio = jnp.ones_like(res_norm)

    final_flags |= jnp.where(jnp.any(issb & (all_wgts <= 0)), ZERO_WEIGHTS, 0)

    # bands not used for shear do not enter any of the sums
    wgt = jnp.where(issb, all_wgts, 0.0)
    # not in upstream (it skips non-shear bands): a zero weight does not remove
    # NaN/inf (0 * nan = nan), so also mask the moments of non-shear bands
    res_mom = jnp.where(issb[:, None], res_mom, 0.0)
    res_mom_cov = jnp.where(issb[:, None, None], res_mom_cov, 0.0)

    flux = jnp.sum(wgt * res_mom[:, MF_IND])
    flux_var = jnp.sum(wgt**2 * res_mom_cov[:, MF_IND, MF_IND])

    # there are a few factors here
    # wgt - the averaging weight for the moments
    # flux_mom_ratio - the ratio of the flux in wgt_res to res
    #  This factor used to properly weight PSF model averages for objects
    #  since the sums are actually things like flux * T. So for the PSF T
    #  we actually average
    #    flux_mom_ratio * sums[4] = (object flux/psf flux) * (psf_flux * T)
    #  since sums[4] = flux * T.
    # mom_norm - sum of the moments weight function
    #  This factor removes the moments dependence on area of the stamp.
    # The flux averages above do not get these factors since we want the
    # weight function to peak at 1 for flux measurements (and only care
    # about the object).
    # masked as above: a non-shear band's flux_mom_ratio or 1/mom_norm can be NaN/inf
    mom_wgt = jnp.where(issb, wgt * flux_mom_ratio / mom_norm, 0.0)
    raw_mom = jnp.sum(mom_wgt[:, None] * res_mom, axis=0)
    raw_mom_cov = jnp.sum(mom_wgt[:, None, None] ** 2 * res_mom_cov, axis=0)
    wgt_sum = jnp.sum(wgt)

    used_shear_bands = issb

    # make sure we flag missing data or all zero weight sums
    final_flags |= jnp.where(
        (jnp.sum(used_shear_bands) > 0) & (wgt_sum <= 0), ZERO_WEIGHTS, 0
    )

    return dict(
        raw_mom=raw_mom,
        raw_mom_cov=raw_mom_cov,
        wgt_sum=wgt_sum,
        final_flags=final_flags.astype(jnp.int32),
        used_shear_bands=used_shear_bands,
        flux=flux,
        flux_var=flux_var,
    )


@jax.jit
def _make_mom_res(*, raw_mom, raw_mom_cov, raw_flux, raw_flux_var) -> GaussMomData:
    """Moments results from band-combined sums.

    Port of ``metadetect.fitting._make_mom_res`` with ``fwhm_reg=0``: shapes and
    size come from the combined sums, while flux, flux error and S/N come from
    the separately averaged flux.
    """
    momres = get_weighted_moments_stats(
        gaussmom_obs=None,
        sums=raw_mom,
        sums_cov=raw_mom_cov,
        npix=0,
    )

    flags = momres.flags | jnp.where(raw_flux <= 0, NONPOS_FLUX, 0)

    var_ok = raw_flux_var > 0
    flux_err = jnp.where(
        var_ok, jnp.sqrt(jnp.where(var_ok, raw_flux_var, 1.0)), jnp.nan
    )
    s2n = jnp.where(var_ok, raw_flux / flux_err, jnp.nan)
    flux_flags = momres.flux_flags | jnp.where(var_ok, 0, NONPOS_VAR)
    flags |= jnp.where(var_ok, 0, NONPOS_VAR)

    return momres._replace(
        flux=raw_flux,
        flux_err=flux_err,
        s2n=s2n,
        flux_flags=flux_flags,
        flags=flags,
    )
