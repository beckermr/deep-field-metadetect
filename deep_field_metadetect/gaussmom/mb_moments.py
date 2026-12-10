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
    MISSING_BAND,
    NONPOS_FLUX,
    NONPOS_VAR,
    PSF_FAILURE,
    ZERO_WEIGHTS,
)


@jax.jit
def fit_mbobs_wavg(*, mbobs, all_psf_res, shear_bands=None, fwhm=1.2):
    """Measure one detection in every band and combine the bands with a weighted
    average.

    JAX version of ``metadetect.fitting.fit_mbobs_wavg`` for the ``wmom``
    fitter (``fwhm_reg=0``). Each band is measured with
    :func:`jax_measure_band_moments` and the bands are then combined with
    :func:`_combine_fit_results_wavg`.

    Unlike upstream, the PSF is not fit here. The PSF moments do not depend on
    the detection, so they are measured once per band by the caller and passed
    in as ``all_psf_res``.

    Parameters
    ----------
    mbobs : sequence of DFMdetObservation
        The (sub-)observations of a single detection, one per band.
    all_psf_res : GaussMomData
        Per-band PSF moments, every field stacked along a leading band axis in
        the same order as ``mbobs``.
    shear_bands : sequence of int, optional
        Indices into ``mbobs`` of the bands used for shear. Default is to use
        all bands.
    fwhm : float, optional
        The FWHM of the Gaussian weight. Default is 1.2.

    Returns
    -------
    data : dict
        The combined result, see :func:`_combine_fit_results_wavg`.
    """
    # TODO: Missing upstream bmask_flags (EDGE_HIT) and the MISSING_BAND handling.
    # Upstream (metadetect.fitting._fit_obs) runs basic pre-checks per band:
    # ZERO_WEIGHTS if no pixel has positive weight, EDGE_HIT if any
    # (bmask & bmask_flags) != 0. These flags are 0 for a normal detection; when
    # non-zero, upstream skips the band (wgt = 0, obj_res = psf_res = None), and
    # the None later adds MISSING_BAND to the summed flags and band_flux_flags,
    # sets band_flux/band_flux_err to NaN and drops the band from
    # used_shear_bands. Here every band is always measured (fixed shapes under
    # jit), so emulate it with masks: force wgt = 0 when flags != 0, then treat
    # wgt <= 0 as "missing" (OR in MISSING_BAND, NaN the band flux, mask the
    # band's moments out of the sums).
    band_res, band_wgts, band_flags = [], [], []
    for obs in mbobs:
        res, wgt, flags = jax_measure_band_moments(obs, fwhm=fwhm)
        band_res.append(res)
        band_wgts.append(wgt)
        band_flags.append(flags)

    all_res = jax.tree_util.tree_map(lambda *a: jnp.stack(a, axis=0), *band_res)
    all_wgts = jnp.stack(band_wgts)
    all_flags = jnp.stack(band_flags)

    if shear_bands is None:
        shear_bands = list(range(len(mbobs)))
    all_is_shear_band = (
        jnp.zeros(len(mbobs), dtype=bool).at[jnp.asarray(shear_bands)].set(True)
    )

    return _combine_fit_results_wavg(
        all_res=all_res,
        all_psf_res=all_psf_res,
        all_wgts=all_wgts,
        all_flags=all_flags,
        all_is_shear_band=all_is_shear_band,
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
    # TODO: upstream (metadetect.fitting._fit_obs, symmetrize=True by default)
    # first applies symmetrize_obs_weights: a pixel's weight is set to zero if
    # its 90/180/270 deg rotations have zero weight, so the mask is invariant

    res = GaussMom(fwhm).go(dfmd_obs_to_gaussmom_obs(obs))
    wgt, flags = get_band_weight(obs.weight)
    return res, wgt, flags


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
                wgt_res_mom[:, MF_IND] / wgt_res_norm / res_mom[:, MF_IND] * res_norm,
            ),
            wgt_res_mom[:, MF_IND] / res_mom[:, MF_IND],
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


@jax.jit
def _combine_fit_results_wavg(
    *,
    all_res: GaussMomData,
    all_psf_res: GaussMomData,
    all_wgts,
    all_flags,
    all_is_shear_band,
):
    """Combine per-band object and PSF moments into one result.

    Port of ``metadetect.fitting._combine_fit_results_wavg`` for the ``wmom``
    fitter (``fwhm_reg=0``). Per-band inputs are stacked along a leading band
    axis.

    Parameters
    ----------
    all_res : GaussMomData
        Per-band object results, every field stacked along a leading band axis.
    all_psf_res : GaussMomData
        Per-band PSF results, stacked the same way.
    all_wgts : jnp.ndarray, shape (nband,)
        Per-band averaging weights (see :func:`get_band_weight`).
    all_flags : jnp.ndarray, shape (nband,)
        Per-band basic failure flags (e.g. ``ZERO_WEIGHTS``).
    all_is_shear_band : jnp.ndarray of bool, shape (nband,)
        Which bands are summed into the shape measurement. All bands still get
        a ``band_flux``.

    Returns
    -------
    data : dict
        ``flags``, ``obj_flags``, ``psf_flags``, ``g1``, ``g2``, ``g_cov``,
        ``T``, ``T_err``, ``T_flags``, ``T_ratio``, ``psf_g1``, ``psf_g2``,
        ``psf_T``, ``s2n``, ``band_flux``, ``band_flux_err``,
        ``band_flux_flags``. Values whose computation was flagged are NaN.
    """
    all_flags = all_flags.astype(jnp.int32)

    # upstream flags INCONSISTENT_BANDS when the per-band inputs differ in length;
    # under jit the shapes are fixed at trace time, so we raise instead
    blens = {
        "all_res": all_res.sums.shape[0],
        "all_psf_res": all_psf_res.sums.shape[0],
        "all_wgts": jnp.shape(all_wgts)[0],
        "all_flags": all_flags.shape[0],
        "all_is_shear_band": all_is_shear_band.shape[0],
    }
    if len(set(blens.values())) != 1:
        raise ValueError(
            f"per-band inputs must have the same number of bands, got {blens}"
        )

    tot_nband = all_res.sums.shape[0]
    nband = jnp.sum(all_is_shear_band)

    sum_data = _sum_bands_wavg(
        all_res=all_res,
        all_wgts=all_wgts,
        all_flags=all_flags,
        all_is_shear_band=all_is_shear_band,
        all_wgt_res=None,
    )
    mdet_flags = sum_data["final_flags"]

    psf_sum_data = _sum_bands_wavg(
        all_res=all_psf_res,
        all_wgts=all_wgts,
        all_flags=all_flags,
        all_is_shear_band=all_is_shear_band,
        all_wgt_res=all_res,
    )
    psf_flags = psf_sum_data["final_flags"]

    # TODO: verify INCONSISTENT_BANDS
    # upstream also flags INCONSISTENT_BANDS when the object and PSF sums used
    # different bands; with stacked inputs both always use all_is_shear_band
    # (upstream skips a band whose result is None or lacks moments, but here
    # every band always has a GaussMomData, so the check can never fire)

    # with no (shear) bands upstream replaces the flags with MISSING_BAND and sets
    # the band fluxes to NaN
    no_shear_bands = (nband == 0) | (tot_nband == 0)
    psf_flags = jnp.where(no_shear_bands, MISSING_BAND, psf_flags)
    mdet_flags = jnp.where(no_shear_bands, MISSING_BAND, mdet_flags)

    # the input flags mark very basic failures and are ORed across all bands
    # these are things like missing and or all zero-weight data, edges, etc.
    flux_flags = all_flags | all_res.flux_flags.astype(jnp.int32)
    flux_flags = jnp.where(no_shear_bands, MISSING_BAND, flux_flags)
    band_flux = jnp.where(no_shear_bands, jnp.nan, all_res.flux)
    band_flux_err = jnp.where(no_shear_bands, jnp.nan, all_res.flux_err)

    psf_ok = psf_flags == 0
    # upstream only divides when the flags are 0; here the division always runs
    # and the results of flagged sums are replaced by NaN below
    psf_wgt_sum = psf_sum_data["wgt_sum"]
    psf_raw_mom = psf_sum_data["raw_mom"] / psf_wgt_sum
    psf_raw_mom_cov = psf_sum_data["raw_mom_cov"] / (psf_wgt_sum**2)
    psf_raw_flux = psf_sum_data["flux"] / psf_wgt_sum
    psf_raw_flux_var = psf_sum_data["flux_var"] / (psf_wgt_sum**2)

    psf_momres = _make_mom_res(
        raw_mom=psf_raw_mom,
        raw_mom_cov=psf_raw_mom_cov,
        raw_flux=psf_raw_flux,
        raw_flux_var=psf_raw_flux_var,
    )

    psf_flags |= jnp.where(psf_ok, psf_momres.flags, 0)
    psf_g1 = jnp.where(psf_ok, psf_momres.e[0], jnp.nan)
    psf_g2 = jnp.where(psf_ok, psf_momres.e[1], jnp.nan)
    psf_T = jnp.where(psf_ok, psf_momres.T, jnp.nan)

    mdet_ok = mdet_flags == 0
    wgt_sum = sum_data["wgt_sum"]
    raw_mom = sum_data["raw_mom"] / wgt_sum
    raw_mom_cov = sum_data["raw_mom_cov"] / (wgt_sum**2)
    raw_flux = sum_data["flux"] / wgt_sum
    raw_flux_var = sum_data["flux_var"] / (wgt_sum**2)

    momres = _make_mom_res(
        raw_mom=raw_mom,
        raw_mom_cov=raw_mom_cov,
        raw_flux=raw_flux,
        raw_flux_var=raw_flux_var,
    )

    mdet_flags |= jnp.where(mdet_ok, momres.flags, 0)
    s2n = jnp.where(mdet_ok, momres.s2n, jnp.nan)
    T = jnp.where(mdet_ok, momres.T, jnp.nan)
    T_err = jnp.where(mdet_ok, momres.T_err, jnp.nan)
    T_flags = jnp.where(mdet_ok, momres.T_flags, 0)
    g1 = jnp.where(mdet_ok, momres.e[0], jnp.nan)
    g2 = jnp.where(mdet_ok, momres.e[1], jnp.nan)
    g_cov = jnp.where(mdet_ok, momres.e_cov, jnp.full((2, 2), jnp.nan))
    T_ratio = jnp.where(mdet_ok & (psf_flags == 0), T / psf_T, jnp.nan)

    mdet_flags |= jnp.where(psf_flags != 0, PSF_FAILURE, 0)

    # now we set the flags as they would have been set in our moments code
    # any PSF failure in a shear band causes a non-zero flags value
    flags = mdet_flags | jnp.bitwise_or.reduce(flux_flags, axis=0)

    return dict(
        flags=flags.astype(jnp.int32),
        obj_flags=mdet_flags.astype(jnp.int32),
        psf_flags=psf_flags.astype(jnp.int32),
        g1=g1,
        g2=g2,
        g_cov=g_cov,
        T=T,
        T_err=T_err,
        T_flags=T_flags.astype(jnp.int32),
        T_ratio=T_ratio,
        psf_g1=psf_g1,
        psf_g2=psf_g2,
        psf_T=psf_T,
        s2n=s2n,
        band_flux=band_flux,
        band_flux_err=band_flux_err,
        band_flux_flags=flux_flags,
    )
