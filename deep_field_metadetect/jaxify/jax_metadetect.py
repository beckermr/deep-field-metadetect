import logging
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from deep_field_metadetect.detect import (
    run_detection_sep,
)
from deep_field_metadetect.gaussmom.mb_moments import (
    fit_mbobs_wavg,
    get_band_weight,
)
from deep_field_metadetect.jaxify import jax_dfmd_defaults, precision_config
from deep_field_metadetect.jaxify.jax_detection import (
    _get_subobs_jax,
    detect_galaxies,
    jax_make_mb_coadd_from_list,
)
from deep_field_metadetect.jaxify.jax_metacal import (
    DEFAULT_SHEARS,
    DEFAULT_STEP,
    jax_metacal_wide_and_deep_psf_matched,
)
from deep_field_metadetect.jaxify.jax_mfrac import jax_compute_mfrac_interp_image
from deep_field_metadetect.jaxify.jax_utils import (
    jax_fit_gauss_mom_obs,
    jax_fit_single_detection,
)
from deep_field_metadetect.jaxify.observation import (
    dfmd_obs_to_ngmix_obs,
    pad_observation,
)

logger = logging.getLogger(__name__)

# TODO: remove leagacy single band to a different file to avoid clutter


def convert_multiband_dfmdet_result_to_strings(result, bands, shears=None):
    """Convert integer indices in dfmdet result to string labels.

    Parameters
    ----------
    result : dict
        Result from jitted core function with integer indices.
        Must contain "dfmdet_res" key with an "mdet_step_idx" field.
    bands : tuple of str
        Band names (e.g., ("g", "r", "i"))
    shears : tuple, optional
        Shear names (e.g., ("noshear", "1p", "1m", "2p", "2m"))
        If None, uses DEFAULT_SHEARS

    Returns
    -------
    result : dict
        New result dict (copy) with string labels instead of integer indices.
        "mdet_step_idx" is replaced with "mdet_step" (strings)
        If present, "kinfo" and "mcal_res" tuples are converted to dicts
    """
    if shears is None:
        shears = DEFAULT_SHEARS

    updated_result = result.copy()
    dfmdet_res = updated_result["dfmdet_res"].copy()

    # Convert mdet_step_idx integers to string labels
    mdet_step_strings = np.array(
        [shears[int(idx)] for idx in dfmdet_res["mdet_step_idx"]], dtype="U7"
    )
    dfmdet_res["mdet_step"] = mdet_step_strings
    del dfmdet_res["mdet_step_idx"]

    updated_result["dfmdet_res"] = dfmdet_res

    # Convert kinfo and mcal_res tuple to dict
    if "kinfo" in updated_result:
        kinfo_tuple = updated_result["kinfo"]
        updated_result["kinfo"] = {bands[i]: kinfo_tuple[i] for i in range(len(bands))}

    if "mcal_res" in updated_result:
        mcal_res_tuple = updated_result["mcal_res"]
        updated_result["mcal_res"] = {
            bands[i]: mcal_res_tuple[i] for i in range(len(bands))
        }

    return updated_result


def _compute_mfrac_at_detections(
    mcal_obs, x_coords, y_coords, det_flag, max_objects, image_fft_size
):
    """Interpolate the masked fraction image at the detection positions.

    Returns zeros if the observation has no masked pixels, and 0 for fill
    (det_flag == 0) entries.
    """

    def get_mfrac_values():
        """Compute interpolated mfrac values."""
        _interp_mfrac = jax_compute_mfrac_interp_image(
            mcal_obs.mfrac,
            mcal_obs.wcs.local(),
            image_fft_size=image_fft_size,
        )
        mfrac_vals = jax.vmap(lambda x, y: _interp_mfrac.xValue(x, y))(
            x_coords, y_coords
        )
        # For fill values (-1, -1), the interpolation will not make sense
        mfrac_vals = jnp.where(
            det_flag == 1,
            mfrac_vals,
            jnp.array(0.0, dtype=precision_config.MFRAC_DTYPE),
        )
        return mfrac_vals.astype(precision_config.MFRAC_DTYPE)

    def get_zero_mfrac():
        """Return zeros when no mfrac data."""
        return jnp.zeros(max_objects, dtype=precision_config.MFRAC_DTYPE)

    return jax.lax.cond(jnp.any(mcal_obs.mfrac > 0), get_mfrac_values, get_zero_mfrac)


@partial(jax.jit, static_argnames=["moment_stamp_size"])
def _fit_detections_wavg(mcal_obs_list, x_coords, y_coords, psf_res, moment_stamp_size):
    """Measure every detection in all bands and combine the bands.

    Parameters
    ----------
    mcal_obs_list : sequence of DFMdetObservation
        Metacalibrated observations for one shear, one per band.
    x_coords, y_coords : array
        Detection coordinates (padded to max_objects).
    psf_res : GaussMomData
        PSF moments, every field stacked along a leading band axis.
    moment_stamp_size : int
        Stamp size for moments.

    Returns
    -------
    comb : dict
        Band-combined results from ``fit_mbobs_wavg``, every value with a
        leading detection axis.
    wgts : array, shape (n_detections, n_bands)
        Per-detection band averaging weights.
    """
    pad_width = moment_stamp_size // 2 + 1
    padded_obs_list = [pad_observation(obs, pad_width) for obs in mcal_obs_list]

    def fit_single(x, y):
        mbobs = [
            _get_subobs_jax(padded_obs, x, y, moment_stamp_size)
            for padded_obs in padded_obs_list
        ]
        wgts = jnp.stack([get_band_weight(obs.weight)[0] for obs in mbobs])
        return fit_mbobs_wavg(mbobs=mbobs, all_psf_res=psf_res), wgts

    return jax.vmap(fit_single)(x_coords + pad_width, y_coords + pad_width)


@partial(
    jax.jit,
    static_argnames=[
        "max_objects",
        "moment_stamp_size",
        "image_fft_size",
    ],
)
def _legacy_single_band_process_detections_for_shear(
    mcal_obs,
    x_coords,
    y_coords,
    det_flag,
    bmask_flags,
    psf_res,
    max_objects,
    moment_stamp_size,
    image_fft_size,
    shear_idx,
):
    """Legacy single-band post-detection processing for a single shear.

    Used only by the legacy single-band pipeline. It handles everything after
    detection:
    - mfrac computation
    - sub-observation extraction
    - moment measurements, fitting each detection directly with
      ``jax_fit_single_detection``

    The multiband pipeline does not use this function; it measures each band
    and combines them with ``fit_mbobs_wavg``. This function validates
    multi-band result.

    Parameters
    ----------
    mcal_obs : DFMdetObservation
        Metacalibrated observation for this shear
    x_coords : array
        Detection x coordinates (padded to max_objects)
    y_coords : array
        Detection y coordinates (padded to max_objects)
    det_flag : array
        Detection flags (1=real, 0=fill)
    bmask_flags : array
        Bmask flags at detection locations
    psf_res : dict
        PSF measurement result
    max_objects : int
        Maximum number of objects
    moment_stamp_size : int
        Stamp size for moments
    image_fft_size : int
        FFT size for images
    shear_idx : int
        Shear index

    Returns
    -------
    batch_results : dict
        Detection results for this shear
    """

    # Compute mfrac values
    def get_mfrac_values():
        """Compute interpolated mfrac values."""
        _interp_mfrac = jax_compute_mfrac_interp_image(
            mcal_obs.mfrac,
            mcal_obs.wcs.local(),
            image_fft_size=image_fft_size,
        )
        mfrac_vals = jax.vmap(lambda x, y: _interp_mfrac.xValue(x, y))(
            x_coords, y_coords
        )
        # For fill values (-1, -1), the interpolation will not make sense
        mfrac_vals = jnp.where(
            det_flag == 1,
            mfrac_vals,
            jnp.array(0.0, dtype=precision_config.MFRAC_DTYPE),
        )
        return mfrac_vals.astype(precision_config.MFRAC_DTYPE)

    def get_zero_mfrac():
        """Return zeros when no mfrac data."""
        return jnp.zeros(max_objects, dtype=precision_config.MFRAC_DTYPE)

    mfrac_vals = jax.lax.cond(
        jnp.any(mcal_obs.mfrac > 0), get_mfrac_values, get_zero_mfrac
    )

    # Pad observations once before extracting sub-observations
    pad_width = moment_stamp_size // 2 + 1
    padded_obs = pad_observation(mcal_obs, pad_width)

    padded_xs = x_coords + pad_width
    padded_ys = y_coords + pad_width

    # Process all detections in batch
    obj_ids = jnp.arange(1, max_objects + 1, dtype=jnp.int64)

    # Fuse extraction and processing into a single vmapped function
    def extract_and_process_single(x, y, obj_id, bmask_flag, mfrac_val, det_flag_val):
        """Extract sub-observations for a single detection and process it."""
        sub_obs = _get_subobs_jax(padded_obs, x, y, moment_stamp_size)

        return jax_fit_single_detection(
            mbobs=sub_obs,
            psf_res=psf_res,
            obj_id=obj_id,
            obj_x=x - pad_width,
            obj_y=y - pad_width,
            shear_idx=shear_idx,
            bmask_flag=bmask_flag,
            mfrac_val=mfrac_val,
            det_flag=det_flag_val,
        )

    # Vectorize the fused extraction + processing
    batch_results = jax.vmap(extract_and_process_single)(
        padded_xs,
        padded_ys,
        obj_ids,
        bmask_flags,
        mfrac_vals,
        det_flag,
    )

    return batch_results


@partial(
    jax.jit,
    static_argnames=[
        "max_objects",
        "moment_stamp_size",
        "image_fft_size",
    ],
)
def _multi_band_process_detections_for_shear(
    mcal_obs_list,
    x_coords,
    y_coords,
    det_flag,
    bmask_flags,
    psf_res,
    max_objects,
    moment_stamp_size,
    image_fft_size,
    shear_idx,
):
    """Multiband post-detection processing for a single shear.

    Every detection is measured in each band, and the bands are combined with
    the upstream metadetect ``wmom`` scheme (weighted average of the raw moment
    sums, see ``deep_field_metadetect.gaussmom.mb_moments``). It handles
    everything after detection:
    - per-band mfrac computation and band-weighted averaging
    - per-band sub-observation extraction and moment measurements
    - per-detection band measurement and combination with ``fit_mbobs_wavg``

    This is deliberately separate from
    ``_legacy_single_band_process_detections_for_shear``, which fits each
    detection directly. Keeping the two paths independent lets the legacy
    single-band result validate the band combination.

    Parameters
    ----------
    mcal_obs_list : sequence of DFMdetObservation
        Metacalibrated observations for this shear, one per measurement band.
    x_coords : array
        Detection x coordinates (padded to max_objects)
    y_coords : array
        Detection y coordinates (padded to max_objects)
    det_flag : array
        Detection flags (1=real, 0=fill)
    bmask_flags : array
        Bmask flags at detection locations
    psf_res : GaussMomData
        PSF moments, every field stacked along a leading band axis in the same
        order as ``mcal_obs_list``.
    max_objects : int
        Maximum number of objects
    moment_stamp_size : int
        Stamp size for moments
    image_fft_size : int
        FFT size for images
    shear_idx : int
        Shear index

    Returns
    -------
    batch_results : dict
        Detection results for this shear, every value with a leading detection
        axis of length ``max_objects``.
    """
    comb, wgts = _fit_detections_wavg(
        mcal_obs_list, x_coords, y_coords, psf_res, moment_stamp_size
    )

    # stack to (n_detections, n_bands)
    mfracs = jnp.stack(
        [
            _compute_mfrac_at_detections(
                mcal_obs, x_coords, y_coords, det_flag, max_objects, image_fft_size
            )
            for mcal_obs in mcal_obs_list
        ],
        axis=1,
    )

    # band-weighted masked fraction arrays are (detection, band)
    wgt_tot = jnp.sum(wgts, axis=1)
    # no usable pixels in any band -> fully masked (upstream Metadetect._get_mfrac)
    mfrac_vals = jnp.where(
        wgt_tot > 0,
        jnp.sum(wgts * mfracs, axis=1) / jnp.where(wgt_tot > 0, wgt_tot, 1.0),
        1.0,
    ).astype(precision_config.MFRAC_DTYPE)

    batch_results = {
        "id": jnp.arange(1, max_objects + 1, dtype=jnp.int64),
        "x": jnp.asarray(x_coords, dtype=jnp.float_),
        "y": jnp.asarray(y_coords, dtype=jnp.float_),
        "mdet_step_idx": jnp.full(max_objects, shear_idx, dtype=jnp.int32),
        "bmask_flags": jnp.asarray(bmask_flags, dtype=jnp.int32),
        "mfrac": mfrac_vals,
        "det_flag": jnp.asarray(det_flag, dtype=jnp.int32),
    }
    for key, val in comb.items():
        batch_results["wmom_" + key] = val

    return batch_results


@partial(
    jax.jit,
    static_argnames=[
        "nxy",
        "nxy_psf",
        "shears",
        "skip_obs_wide_corrections",
        "skip_obs_deep_corrections",
        "return_k_info",
        "force_stepk_field",
        "force_maxk_field",
        "force_stepk_psf",
        "force_maxk_psf",
        "psf_fft_size",
        "image_fft_size",
        "reconv_psf_dk",
        "reconv_psf_kim_size",
        "max_objects",
        "moment_stamp_size",
        "return_debug_info",
    ],
)
def _jax_single_band_deep_field_metadetect_core(
    obs_wide,
    obs_deep,
    obs_deep_noise,
    nxy,
    nxy_psf,
    step=DEFAULT_STEP,
    shears=None,
    skip_obs_wide_corrections=False,
    skip_obs_deep_corrections=False,
    return_k_info=False,
    force_stepk_field=0.0,
    force_maxk_field=0.0,
    force_stepk_psf=0.0,
    force_maxk_psf=0.0,
    psf_fft_size=jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE,
    image_fft_size=jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE,
    reconv_psf_dk=jax_dfmd_defaults.DEFAULT_RECONV_DK,
    reconv_psf_kim_size=jax_dfmd_defaults.DEFAULT_KIM_SIZE,
    max_objects=jax_dfmd_defaults.MAX_OBJECTS,
    moment_stamp_size=jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE,
    return_debug_info=False,
):
    """JIT-compiled core of the legacy single-band pipeline (JAX peak finder).

    This is the jitable core implementation. Use `jax_single_band_deep_field_metadetect`
    for the wrapper with additional options.
    This serves as a validation.

    Parameters
    ----------
    obs_wide : DFMdetObservation
        The wide-field observation.
    obs_deep : DFMdetObservation
        The deep-field observation.
    obs_deep_noise : DFMdetObservation
        The deep-field noise observation.
    nxy: int
        Image size
    nxy_psf: int
        PSF size
    step : float, optional
        The step size for the metacalibration, by default DEFAULT_STEP.
    shears : tuple, optional
        The shears to use for the metacalibration, by default DEFAULT_SHEARS
        if set to None.
    skip_obs_wide_corrections : bool, optional
        Skip the observation corrections for the wide-field observations,
        by default False.
    skip_obs_deep_corrections : bool, optional
        Skip the observation corrections for the deep-field observations,
        by default False.
    return_k_info : bool, optional
        return _force stepk and maxk values in the following order
        _force_stepk_field, _force_maxk_field, _force_stepk_psf, _force_maxk_psf.
        Used mainly for testing.
    force_stepk_field : float, optional
        Force stepk for drawing field images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_maxk_field: float, optional
        Force maxk for drawing field images.
        Defaults to 0.0, which lets Galsim choose the value.
        Used mainly for testing.
    force_stepk_psf: float, optional
        Force stepk for drawing PSF images.
        Defaults to 0.0, which lets Galsim choose the value.
        Used mainly for testing.
    force_maxk_psf: float, optional
        Force stepk for drawing PSF images
        Defaults to 0.0, which lets Galsim choose the value.
        Used mainly for testing.
    psf_fft_size : int, optional
        FFT size for PSF rendering operations.
        Default is jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE.
    image_fft_size : int, optional
        FFT size for image convolution operations.
        Default is jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE.
    reconv_psf_dk: float
        The Fourier-space pixel scale used for reconv psf computation.
        Default: jax_dfmd_defaults.DEFAULT_RECONV_DK
    reconv_psf_kim_size: int
        k image size used for reconv psf computation
        Default: jax_dfmd_defaults.DEFAULT_KIM_SIZE
    max_objects: int
        Max number of objects in a field
        Default: jax_dfmd_defaults.MAX_OBJECTS
    moment_stamp_size: int, optional
        The size of the stamp (box_size) used for moment measurements.
        This determines the padding width (moment_stamp_size // 2) applied
        to observations before extracting sub-observations.
        Default: jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE.
    return_debug_info: bool
        return detections and mcal_res for debugging

    Returns
    -------
    result : dict
        A dictionary containing the requested results with the following keys:
        - "dfmdet_res" : dict (always present)
            The deep-field metadetection results as a dictionary containing
            detection and measurement results for all shears. Keys include:
            - id, x, y, mdet_step_idx (int), bmask_flags, mfrac
            - wmom_flags, wmom_g1, wmom_g2, wmom_T_ratio, wmom_psf_T, wmom_s2n
            Note: mdet_step_idx is an integer. Wrapper function converts to strings.
        - "kinfo" : tuple (only if return_k_info=True)
            Tuple containing (_force_stepk_field, _force_maxk_field,
            _force_stepk_psf, _force_maxk_psf).
        - "mcal_res" : dict (only if return_debug_info=True)
            The metacalibration results.
        - "detections" : list (only if return_debug_info=True)
            List of detection catalogs for each shear.
    """
    if shears is None:
        shears = DEFAULT_SHEARS

    mcal_res = jax_metacal_wide_and_deep_psf_matched(
        obs_wide=obs_wide,
        obs_deep=obs_deep,
        obs_deep_noise=obs_deep_noise,
        nxy=nxy,
        nxy_psf=nxy_psf,
        step=step,
        shears=shears,
        skip_obs_wide_corrections=skip_obs_wide_corrections,
        skip_obs_deep_corrections=skip_obs_deep_corrections,
        return_k_info=return_k_info,
        force_stepk_field=force_stepk_field,
        force_maxk_field=force_maxk_field,
        force_stepk_psf=force_stepk_psf,
        force_maxk_psf=force_maxk_psf,
        psf_fft_size=psf_fft_size,
        image_fft_size=image_fft_size,
        reconv_psf_dk=reconv_psf_dk,
        reconv_psf_kim_size=reconv_psf_kim_size,
    )

    if return_k_info:
        mcal_res, kinfo = mcal_res

    psf_res = jax_fit_gauss_mom_obs(mcal_res["noshear"].psf)  # jitted
    all_detection_results = []
    detections = []
    for shear_idx, shear in enumerate(shears):
        # Use the standard deviation of the noise image as the noise threshold
        noise_level = jnp.std(mcal_res[shear].noise)
        _, detres, _, det_flag = detect_galaxies(
            mcal_res[shear].image, noise=noise_level, max_objects=max_objects
        )

        x_coords = detres[:, 1]
        y_coords = detres[:, 0]

        # Compute bmask_flags only for actual detections
        valid_mask = det_flag == 1
        ixc = jnp.where(valid_mask, (x_coords + 0.5).astype(int), 0)
        iyc = jnp.where(valid_mask, (y_coords + 0.5).astype(int), 0)
        bmask_flags = jnp.where(valid_mask, mcal_res[shear].bmask[iyc, ixc], 0)
        detections.append(detres)

        # Legacy single-band post-detection processing (direct per-detection fit)
        # This includes: mfrac computation, sub-obs extraction, and moment measurements
        batch_results = _legacy_single_band_process_detections_for_shear(
            mcal_res[shear],
            x_coords,
            y_coords,
            det_flag,
            bmask_flags,
            psf_res,
            max_objects,
            moment_stamp_size,
            image_fft_size,
            shear_idx,
        )

        all_detection_results.append(batch_results)

    # Concatenate all batched results at once
    dfmdet_res = jax.tree_util.tree_map(
        lambda *arrays: jnp.concatenate(arrays), *all_detection_results
    )

    result = {"dfmdet_res": dfmdet_res}

    if return_k_info:
        result["kinfo"] = kinfo

    if return_debug_info:
        result["mcal_res"] = mcal_res
        result["detections"] = detections

    return result


def jax_single_band_deep_field_metadetect(
    obs_wide,
    obs_deep,
    obs_deep_noise,
    nxy,
    nxy_psf,
    step=DEFAULT_STEP,
    shears=None,
    skip_obs_wide_corrections=False,
    skip_obs_deep_corrections=False,
    nodet_flags=0,
    return_k_info=False,
    force_stepk_field=0.0,
    force_maxk_field=0.0,
    force_stepk_psf=0.0,
    force_maxk_psf=0.0,
    psf_fft_size=jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE,
    image_fft_size=jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE,
    reconv_psf_dk=jax_dfmd_defaults.DEFAULT_RECONV_DK,
    reconv_psf_kim_size=jax_dfmd_defaults.DEFAULT_KIM_SIZE,
    max_objects=jax_dfmd_defaults.MAX_OBJECTS,
    moment_stamp_size=jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE,
    use_sep=False,
    return_debug_info=False,
):
    """Legacy single-band deep-field metadetection.

    Runs deep-field metadetection for a simple scenario of a single band
    with a single image per band using only post-PSF Gaussian weighted moments.
    This serves as a validation for multi-band.

    Parameters
    ----------
    obs_wide : DFMdetObservation
        The wide-field observation.
    obs_deep : DFMdetObservation
        The deep-field observation.
    obs_deep_noise : DFMdetObservation
        The deep-field noise observation.
    nxy: int
        Image size
    nxy_psf: int
        PSF size
    step : float, optional
        The step size for the metacalibration, by default DEFAULT_STEP.
    shears : list, optional
        The shears to use for the metacalibration, by default DEFAULT_SHEARS
        if set to None.
    skip_obs_wide_corrections : bool, optional
        Skip the observation corrections for the wide-field observations,
        by default False.
    skip_obs_deep_corrections : bool, optional
        Skip the observation corrections for the deep-field observations,
        by default False.
    nodet_flags : int, optional
        The bmask flags marking area in the image to skip, by default 0.
    return_k_info : bool, optional
        return _force stepk and maxk values in the following order
        _force_stepk_field, _force_maxk_field, _force_stepk_psf, _force_maxk_psf.
        Used mainly for testing.
    force_stepk_field : float, optional
        Force stepk for drawing field images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_maxk_field: float, optional
        Force maxk for drawing field images.
        Defaults to 0.0, which lets Galsim choose the value.
        Used mainly for testing.
    force_stepk_psf: float, optional
        Force stepk for drawing PSF images.
        Defaults to 0.0, which lets Galsim choose the value.
        Used mainly for testing.
    force_maxk_psf: float, optional
        Force stepk for drawing PSF images
        Defaults to 0.0, which lets Galsim choose the value.
        Used mainly for testing.
    psf_fft_size : int, optional
        FFT size for PSF rendering operations.
        Default is jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE.
    image_fft_size : int, optional
        FFT size for image convolution operations.
        Default is jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE.
    reconv_psf_dk: float
        The Fourier-space pixel scale used for reconv psf computation.
        Default: jax_dfmd_defaults.DEFAULT_RECONV_DK
    reconv_psf_kim_size: int
        k image size used for reconv psf computation
        Default: jax_dfmd_defaults.DEFAULT_KIM_SIZE
    max_objects: int
        Max number of objects in a field
        Default: jax_dfmd_defaults.MAX_OBJECTS
    moment_stamp_size: int, optional
        The size of the stamp (box_size) used for moment measurements.
        This determines the padding width (moment_stamp_size // 2) applied
        to observations before extracting sub-observations.
        Default: jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE.
    use_sep: bool
        use sep for detection. Otherwise jax peak finder is used.
    return_debug_info: bool
        return detections and mcal_res for debugging

    Returns
    -------
    result : dict
        A dictionary containing the requested results with the following keys:
        - "dfmdet_res" : dict (always present)
            The deep-field metadetection results as a dictionary containing
            detection and measurement results for all shears. Keys include:
            - id, x, y, mdet_step, bmask_flags, mfrac
            - wmom_flags, wmom_g1, wmom_g2, wmom_T_ratio, wmom_psf_T, wmom_s2n
        - "kinfo" : tuple (only if return_k_info=True)
            Tuple containing (_force_stepk_field, _force_maxk_field,
            _force_stepk_psf, _force_maxk_psf).
        - "mcal_res" : dict (only if return_debug_info=True)
            The metacalibration results.
        - "detections" : list (only if return_debug_info=True)
            List of detection catalogs for each shear.
    """
    if shears is None:
        shears = DEFAULT_SHEARS

    # Use the jitted core function when not using SEP
    if not use_sep:
        result = _jax_single_band_deep_field_metadetect_core(
            obs_wide=obs_wide,
            obs_deep=obs_deep,
            obs_deep_noise=obs_deep_noise,
            nxy=nxy,
            nxy_psf=nxy_psf,
            step=step,
            shears=shears,
            skip_obs_wide_corrections=skip_obs_wide_corrections,
            skip_obs_deep_corrections=skip_obs_deep_corrections,
            return_k_info=return_k_info,
            force_stepk_field=force_stepk_field,
            force_maxk_field=force_maxk_field,
            force_stepk_psf=force_stepk_psf,
            force_maxk_psf=force_maxk_psf,
            psf_fft_size=psf_fft_size,
            image_fft_size=image_fft_size,
            reconv_psf_dk=reconv_psf_dk,
            reconv_psf_kim_size=reconv_psf_kim_size,
            max_objects=max_objects,
            moment_stamp_size=moment_stamp_size,
            return_debug_info=return_debug_info,
        )

        dfmdet_res = result["dfmdet_res"]

        # Log detection counts (happens outside jit)
        for shear_idx, shear in enumerate(shears):
            mask = dfmdet_res["mdet_step_idx"] == shear_idx
            num_detections = jnp.sum(mask).item()
            logger.debug("shear=%s, num detections: %d", shear, num_detections)

        # Convert mdet_step_idx integers to string labels
        mdet_step_strings = np.array(
            [shears[int(idx)] for idx in dfmdet_res["mdet_step_idx"]], dtype="U7"
        )
        dfmdet_res["mdet_step"] = mdet_step_strings
        del dfmdet_res["mdet_step_idx"]

        result["dfmdet_res"] = dfmdet_res
        return result

    # SEP detection path (legacy, not jitted)
    mcal_res = jax_metacal_wide_and_deep_psf_matched(
        obs_wide=obs_wide,
        obs_deep=obs_deep,
        obs_deep_noise=obs_deep_noise,
        nxy=nxy,
        nxy_psf=nxy_psf,
        step=step,
        shears=shears,
        skip_obs_wide_corrections=skip_obs_wide_corrections,
        skip_obs_deep_corrections=skip_obs_deep_corrections,
        return_k_info=return_k_info,
        force_stepk_field=force_stepk_field,
        force_maxk_field=force_maxk_field,
        force_stepk_psf=force_stepk_psf,
        force_maxk_psf=force_maxk_psf,
        psf_fft_size=psf_fft_size,
        image_fft_size=image_fft_size,
        reconv_psf_dk=reconv_psf_dk,
        reconv_psf_kim_size=reconv_psf_kim_size,
    )

    if return_k_info:
        mcal_res, kinfo = mcal_res

    psf_res = jax_fit_gauss_mom_obs(mcal_res["noshear"].psf)  # jitted
    all_detection_results = []
    detections = []
    for shear_idx, shear in enumerate(shears):
        if use_sep:
            obs = dfmd_obs_to_ngmix_obs(mcal_res[shear])
            detres = run_detection_sep(obs, nodet_flags=nodet_flags, detect_thresh=3)
            num_detections = len(detres["catalog"]["x"])
            logger.debug("num detections: %d", num_detections)

            # Pad SEP detections to max_objects
            if num_detections > max_objects:
                # Truncate if we have more detections than max_objects
                x_coords = jnp.array(detres["catalog"]["x"][:max_objects])
                y_coords = jnp.array(detres["catalog"]["y"][:max_objects])
                det_flag = jnp.ones(max_objects, dtype=jnp.int32)
            else:
                # Pad to max_objects with fill values
                x_coords = jnp.concatenate(
                    [
                        jnp.array(detres["catalog"]["x"]),
                        jnp.full(max_objects - num_detections, -1.0),
                    ]
                )
                y_coords = jnp.concatenate(
                    [
                        jnp.array(detres["catalog"]["y"]),
                        jnp.full(max_objects - num_detections, -1.0),
                    ]
                )
                det_flag = jnp.concatenate(
                    [
                        jnp.ones(num_detections, dtype=jnp.int32),
                        jnp.zeros(max_objects - num_detections, dtype=jnp.int32),
                    ]
                )

            # Compute bmask_flags for detections (capped at max_objects)
            num_to_process = min(num_detections, max_objects)
            ixc = (x_coords[:num_to_process] + 0.5).astype(int)
            iyc = (y_coords[:num_to_process] + 0.5).astype(int)
            bmask_flags_actual = obs.bmask[iyc, ixc]

            if num_detections >= max_objects:
                bmask_flags = bmask_flags_actual
            else:
                bmask_flags = jnp.concatenate(
                    [
                        bmask_flags_actual,
                        jnp.zeros(
                            max_objects - num_detections, dtype=bmask_flags_actual.dtype
                        ),
                    ]
                )

            detections.append(detres["catalog"])

        # Legacy single-band post-detection processing (direct per-detection fit)
        # This includes: mfrac computation, sub-obs extraction, and moment measurements
        batch_results = _legacy_single_band_process_detections_for_shear(
            mcal_res[shear],
            x_coords,
            y_coords,
            det_flag,
            bmask_flags,
            psf_res,
            max_objects,
            moment_stamp_size,
            image_fft_size,
            shear_idx,
        )

        all_detection_results.append(batch_results)

    # Concatenate all batched results at once
    dfmdet_res = jax.tree_util.tree_map(
        lambda *arrays: jnp.concatenate(arrays), *all_detection_results
    )

    # Convert mdet_step_idx integers to string labels to match original format
    mdet_step_strings = np.array(
        [DEFAULT_SHEARS[int(idx)] for idx in dfmdet_res["mdet_step_idx"]], dtype="U7"
    )
    dfmdet_res["mdet_step"] = mdet_step_strings
    del dfmdet_res["mdet_step_idx"]

    result = {"dfmdet_res": dfmdet_res}

    if return_k_info:
        result["kinfo"] = kinfo

    if return_debug_info:
        result["mcal_res"] = mcal_res
        result["detections"] = detections

    return result


@partial(
    jax.jit,
    static_argnames=[
        "nxy",
        "nxy_psf",
        "n_bands",
        "detband_indices",
        "shears",
        "skip_obs_wide_corrections",
        "skip_obs_deep_corrections",
        "return_k_info",
        "force_stepk_field",
        "force_maxk_field",
        "force_stepk_psf",
        "force_maxk_psf",
        "psf_fft_size",
        "image_fft_size",
        "reconv_psf_dk",
        "reconv_psf_kim_size",
        "max_objects",
        "moment_stamp_size",
        "return_debug_info",
    ],
)
def jax_multi_band_deep_field_metadetect_jitted(
    mb_obs_wide,
    mb_obs_deep,
    mb_obs_deep_noise,
    nxy,
    nxy_psf,
    n_bands,
    detband_indices=None,
    step=DEFAULT_STEP,
    shears=None,
    skip_obs_wide_corrections=False,
    skip_obs_deep_corrections=False,
    return_k_info=False,
    force_stepk_field=0.0,
    force_maxk_field=0.0,
    force_stepk_psf=0.0,
    force_maxk_psf=0.0,
    psf_fft_size=jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE,
    image_fft_size=jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE,
    reconv_psf_dk=jax_dfmd_defaults.DEFAULT_RECONV_DK,
    reconv_psf_kim_size=jax_dfmd_defaults.DEFAULT_KIM_SIZE,
    max_objects=jax_dfmd_defaults.MAX_OBJECTS,
    moment_stamp_size=jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE,
    return_debug_info=False,
):
    """JIT-compiled core function for multi-band observations.

    This is the jitable core implementation. Use `jax_multi_band_deep_field_metadetect`
    for a dict-based API wrapper.

    Parameters
    ----------
    mb_obs_wide : DFMdetMultiBandObsList
        Multi-band wide-field observations (one DFMdetObservation per band).
    mb_obs_deep : DFMdetMultiBandObsList
        Multi-band deep-field observations.
    mb_obs_deep_noise : DFMdetMultiBandObsList
        Multi-band deep-field noise observations.
    nxy: int
        Image size
    nxy_psf: int
        PSF size
    n_bands : int
        Number of bands. Must match the length of mb_obs_wide, mb_obs_deep,
        and mb_obs_deep_noise.
    detband_indices : tuple of int, optional
        Tuple of band indices (e.g., (0, 1, 2)) to use for detection coadd
        and measurements. Metacalibration (shearing) is only performed on these
        bands to optimize computation. If None, all bands are used. Default is None.
    step : float, optional
        The step size for the metacalibration, by default DEFAULT_STEP.
    shears : list, optional
        The shears to use for the metacalibration, by default DEFAULT_SHEARS
        if set to None.
    skip_obs_wide_corrections : bool, optional
        Skip the observation corrections for the wide-field observations,
        by default False.
    skip_obs_deep_corrections : bool, optional
        Skip the observation corrections for the deep-field observations,
        by default False.
    return_k_info : bool, optional
        return _force stepk and maxk values in the following order
        _force_stepk_field, _force_maxk_field, _force_stepk_psf, _force_maxk_psf.
        Used mainly for testing.
    force_stepk_field : float, optional
        Force stepk for drawing field images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_maxk_field: float, optional
        Force maxk for drawing field images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_stepk_psf: float, optional
        Force stepk for drawing PSF images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_maxk_psf: float, optional
        Force stepk for drawing PSF images
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    psf_fft_size : int, optional
        FFT size for PSF rendering operations.
        Default is jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE.
    image_fft_size : int, optional
        FFT size for image convolution operations.
        Default is jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE.
    reconv_psf_dk: float
        The Fourier-space pixel scale used for reconv psf computation.
        Default: jax_dfmd_defaults.DEFAULT_RECONV_DK
    reconv_psf_kim_size: int
        k image size used for reconv psf computation
        Default: jax_dfmd_defaults.DEFAULT_KIM_SIZE
    max_objects: int
        Max number of objects in a field
        Default: jax_dfmd_defaults.MAX_OBJECTS
    moment_stamp_size: int, optional
        The size of the stamp (box_size) used for moment measurements.
        This determines the padding width (moment_stamp_size // 2) applied
        to observations before extracting sub-observations.
        Default: jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE.
    return_debug_info: bool
        return detections and mcal_res for debugging

    Returns
    -------
    result : dict
        A dictionary containing the requested results with the following keys:

        - "dfmdet_res" : dict (always present)
            The deep-field metadetection results, one row per (detection, shear).
            Bands in detband_indices are measured separately and combined with
            the upstream metadetect ``wmom`` weighted average of the raw moment
            sums (see ``deep_field_metadetect.gaussmom.mb_moments``).
            Keys include:
            - id, x, y, mdet_step_idx (int), bmask_flags, mfrac, det_flag
            - wmom_flags, wmom_obj_flags, wmom_psf_flags, wmom_g1, wmom_g2,
              wmom_g_cov, wmom_T, wmom_T_err, wmom_T_flags, wmom_T_ratio,
              wmom_psf_g1, wmom_psf_g2, wmom_psf_T, wmom_s2n
            - wmom_band_flux, wmom_band_flux_err, wmom_band_flux_flags with
              shape (n, n_detbands), in detband_indices order
            NOTE: mdet_step_idx is an integer. The wrapper function
            converts it to strings.
        - "kinfo" : tuple (only if return_k_info=True)
            Tuple containing (_force_stepk_field, _force_maxk_field,
            _force_stepk_psf, _force_maxk_psf) for each band in detband_indices,
            in the order specified by detband_indices.
        - "mcal_res" : tuple (only if return_debug_info=True)
            The metacalibration results for each band in detband_indices, as a tuple
            in the order specified by detband_indices.
        - "detections" : list (only if return_debug_info=True)
            List of detection catalogs for each shear.
    """
    if shears is None:
        shears = DEFAULT_SHEARS

    if detband_indices is None:
        detband_indices = tuple(range(n_bands))

    # shear images for each band
    # Only process bands that will be used for measurements (detband_indices)
    mcal_res_dict = {}
    kinfo_dict = {}
    # TODO: vmap this?
    for band_idx in detband_indices:
        mcal_res = jax_metacal_wide_and_deep_psf_matched(
            obs_wide=mb_obs_wide[band_idx][0],
            obs_deep=mb_obs_deep[band_idx][0],
            obs_deep_noise=mb_obs_deep_noise[band_idx][0],
            nxy=nxy,
            nxy_psf=nxy_psf,
            step=step,
            shears=shears,
            skip_obs_wide_corrections=skip_obs_wide_corrections,
            skip_obs_deep_corrections=skip_obs_deep_corrections,
            return_k_info=return_k_info,
            force_stepk_field=force_stepk_field,
            force_maxk_field=force_maxk_field,
            force_stepk_psf=force_stepk_psf,
            force_maxk_psf=force_maxk_psf,
            psf_fft_size=psf_fft_size,
            image_fft_size=image_fft_size,
            reconv_psf_dk=reconv_psf_dk,
            reconv_psf_kim_size=reconv_psf_kim_size,
        )

        if return_k_info:
            mcal_res, kinfo_band = mcal_res
            kinfo_dict[band_idx] = kinfo_band

        mcal_res_dict[band_idx] = mcal_res

    # Compute PSF results (for each band in detband_indices)
    psf_res_dict = {}
    for band_idx in detband_indices:
        psf_res_dict[band_idx] = jax_fit_gauss_mom_obs(
            mcal_res_dict[band_idx]["noshear"].psf
        )
    # stacked along a leading band axis, in detband_indices order
    psf_res = jax.tree_util.tree_map(
        lambda *a: jnp.stack(a, axis=0),
        *[psf_res_dict[band_idx] for band_idx in detband_indices],
    )

    # For each shear, create observation list and run detection and measurements
    all_detection_results = []
    detections = []
    for shear_idx, shear in enumerate(shears):
        # Create coadd using detband_indices and run detection
        detobs_list = [mcal_res_dict[band_idx][shear] for band_idx in detband_indices]
        detobs = jax_make_mb_coadd_from_list(detobs_list)

        noise_level = jnp.std(detobs.noise)
        _, detres, _, det_flag = detect_galaxies(
            detobs.image, noise=noise_level, max_objects=max_objects
        )

        x_coords = detres[:, 1]
        y_coords = detres[:, 0]

        # Compute bmask_flags only for actual detections
        valid_mask = det_flag == 1
        ixc = jnp.where(valid_mask, (x_coords + 0.5).astype(int), 0)
        iyc = jnp.where(valid_mask, (y_coords + 0.5).astype(int), 0)
        bmask_flags = jnp.where(valid_mask, detobs.bmask[iyc, ixc], 0)
        detections.append(detres)

        # Measure every detection in each band, then combine the bands
        # (upstream metadetect ``wmom``: weighted average of raw moment sums)
        batch_results = _multi_band_process_detections_for_shear(
            [mcal_res_dict[band_idx][shear] for band_idx in detband_indices],
            x_coords,
            y_coords,
            det_flag,
            bmask_flags,
            psf_res,
            max_objects,
            moment_stamp_size,
            image_fft_size,
            shear_idx,
        )

        all_detection_results.append(batch_results)

    # Concatenate all batched results at once
    dfmdet_res = jax.tree_util.tree_map(
        lambda *arrays: jnp.concatenate(arrays), *all_detection_results
    )

    result = {"dfmdet_res": dfmdet_res}

    if return_k_info:
        result["kinfo"] = tuple(kinfo_dict[band_idx] for band_idx in detband_indices)

    if return_debug_info:
        result["mcal_res"] = tuple(
            mcal_res_dict[band_idx] for band_idx in detband_indices
        )
        result["detections"] = detections

    return result


def jax_multi_band_deep_field_metadetect(
    obs_wide,
    obs_deep,
    obs_deep_noise,
    nxy,
    nxy_psf,
    detbands=None,
    step=DEFAULT_STEP,
    shears=None,
    skip_obs_wide_corrections=False,
    skip_obs_deep_corrections=False,
    return_k_info=False,
    force_stepk_field=0.0,
    force_maxk_field=0.0,
    force_stepk_psf=0.0,
    force_maxk_psf=0.0,
    psf_fft_size=jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE,
    image_fft_size=jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE,
    reconv_psf_dk=jax_dfmd_defaults.DEFAULT_RECONV_DK,
    reconv_psf_kim_size=jax_dfmd_defaults.DEFAULT_KIM_SIZE,
    max_objects=jax_dfmd_defaults.MAX_OBJECTS,
    moment_stamp_size=jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE,
    return_debug_info=False,
):
    """Run deep-field metadetection for multi-band observations using JAX.

    This is a wrapper function that provides a dict-based API for convenience.
    It converts dict inputs to MultiBandObsList and calls the jitted core function.

    Parameters
    ----------
    obs_wide : dict
        Dictionary of wide-field DFMdetObservation objects keyed by band name.
    obs_deep : dict
        Dictionary of deep-field DFMdetObservation objects keyed by band name.
    obs_deep_noise : dict
        Dictionary of deep-field noise DFMdetObservation objects keyed by band name.
    nxy: int
        Image size
    nxy_psf: int
        PSF size
    detbands : tuple of str, optional
        tuple of band names to use for detection. If None, all bands
        in obs_wide are used for detection. Default is None.
    step : float, optional
        The step size for the metacalibration, by default DEFAULT_STEP.
    shears : list, optional
        The shears to use for the metacalibration, by default DEFAULT_SHEARS
        if set to None.
    skip_obs_wide_corrections : bool, optional
        Skip the observation corrections for the wide-field observations,
        by default False.
    skip_obs_deep_corrections : bool, optional
        Skip the observation corrections for the deep-field observations,
        by default False.
    return_k_info : bool, optional
        return _force stepk and maxk values in the following order
        _force_stepk_field, _force_maxk_field, _force_stepk_psf, _force_maxk_psf.
        Used mainly for testing.
    force_stepk_field : float, optional
        Force stepk for drawing field images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_maxk_field: float, optional
        Force maxk for drawing field images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_stepk_psf: float, optional
        Force stepk for drawing PSF images.
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    force_maxk_psf: float, optional
        Force stepk for drawing PSF images
        Defaults to 0.0, which lets JaxGalsim choose the value.
        Used mainly for testing.
    psf_fft_size : int, optional
        FFT size for PSF rendering operations.
        Default is jax_dfmd_defaults.DEFAULT_PSF_FFT_SIZE.
    image_fft_size : int, optional
        FFT size for image convolution operations.
        Default is jax_dfmd_defaults.DEFAULT_IMAGE_FFT_SIZE.
    reconv_psf_dk: float
        The Fourier-space pixel scale used for reconv psf computation.
        Default: jax_dfmd_defaults.DEFAULT_RECONV_DK
    reconv_psf_kim_size: int
        k image size used for reconv psf computation
        Default: jax_dfmd_defaults.DEFAULT_KIM_SIZE
    max_objects: int
        Max number of objects in a field
        Default: jax_dfmd_defaults.MAX_OBJECTS
    moment_stamp_size: int, optional
        The size of the stamp (box_size) used for moment measurements.
        This determines the padding width (moment_stamp_size // 2) applied
        to observations before extracting sub-observations.
        Default: jax_dfmd_defaults.DEFAULT_MOMENT_STAMP_SIZE.
    return_debug_info: bool
        return detections and mcal_res for debugging

    Returns
    -------
    result : dict
        A dictionary containing the requested results with the following keys:

        - "dfmdet_res" : dict (always present)
            The deep-field metadetection results, one row per (detection, shear),
            with the measurement bands combined (upstream metadetect ``wmom``
            weighted average). Keys include:
            - id, x, y, mdet_step, bmask_flags, mfrac, det_flag
            - wmom_flags, wmom_obj_flags, wmom_psf_flags, wmom_g1, wmom_g2,
              wmom_g_cov, wmom_T, wmom_T_err, wmom_T_flags, wmom_T_ratio,
              wmom_psf_g1, wmom_psf_g2, wmom_psf_T, wmom_s2n
            - wmom_band_flux, wmom_band_flux_err, wmom_band_flux_flags with
              shape (n, len(detbands)), in detbands order
        - "kinfo" : dict (only if return_k_info=True)
            Dictionary keyed by band name containing tuples with
            (_force_stepk_field, _force_maxk_field, _force_stepk_psf, _force_maxk_psf).
        - "mcal_res" : dict (only if return_debug_info=True)
            The metacalibration results for each band, keyed by band name.
        - "detections" : list (only if return_debug_info=True)
            List of detection catalogs for each shear.
    """
    from deep_field_metadetect.jaxify.observation import (
        DFMdetMultiBandObsList,
        DFMdetObsList,
    )

    # Convert inputs to MultiBandObsList
    bands = tuple(obs_wide.keys())
    mb_obs_wide = DFMdetMultiBandObsList(
        [DFMdetObsList([obs_wide[band]]) for band in bands]
    )
    mb_obs_deep = DFMdetMultiBandObsList(
        [DFMdetObsList([obs_deep[band]]) for band in bands]
    )
    mb_obs_deep_noise = DFMdetMultiBandObsList(
        [DFMdetObsList([obs_deep_noise[band]]) for band in bands]
    )

    # Convert band names to indices for jitted function
    n_bands = len(bands)
    if detbands is not None:
        detband_indices = tuple(bands.index(band) for band in detbands)
    else:
        detband_indices = None  # all are used

    # Call jitted core function
    result = jax_multi_band_deep_field_metadetect_jitted(
        mb_obs_wide=mb_obs_wide,
        mb_obs_deep=mb_obs_deep,
        mb_obs_deep_noise=mb_obs_deep_noise,
        nxy=nxy,
        nxy_psf=nxy_psf,
        n_bands=n_bands,
        detband_indices=detband_indices,
        step=step,
        shears=shears,
        skip_obs_wide_corrections=skip_obs_wide_corrections,
        skip_obs_deep_corrections=skip_obs_deep_corrections,
        return_k_info=return_k_info,
        force_stepk_field=force_stepk_field,
        force_maxk_field=force_maxk_field,
        force_stepk_psf=force_stepk_psf,
        force_maxk_psf=force_maxk_psf,
        psf_fft_size=psf_fft_size,
        image_fft_size=image_fft_size,
        reconv_psf_dk=reconv_psf_dk,
        reconv_psf_kim_size=reconv_psf_kim_size,
        max_objects=max_objects,
        moment_stamp_size=moment_stamp_size,
        return_debug_info=return_debug_info,
    )

    # Convert integer indices to string labels
    result = convert_multiband_dfmdet_result_to_strings(result, bands, shears)

    return result
